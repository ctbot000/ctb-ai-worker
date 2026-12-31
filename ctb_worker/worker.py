"""The worker itself: it picks its next task, does it, and plans new ones when it runs out."""

import asyncio
import copy
import json
import logging
from collections.abc import Awaitable, Callable, Iterable
from contextlib import AsyncExitStack
from datetime import datetime, timedelta
from typing import Any, Literal

from croniter import croniter
from pydantic_ai import (
    Agent,
    ApprovalRequired,
    CallDeferred,
    Conversation,
    ConversationTypeAdapter,
    DeferredToolRequests,
    DeferredToolResults,
    RunContext,
    ToolDenied,
    capture_run_conversation,
)
from pydantic_ai.capabilities import Hooks
from pydantic_ai.exceptions import (
    ModelAuthenticationError,
    ModelConnectionError,
    ModelFeatureUnsupportedError,
    ModelNotFoundError,
    ModelQuotaExceededError,
    ModelRateLimitError,
    ModelServerError,
    ModelUnavailableError,
    UsageLimitExceeded,
)
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.models import Model, ModelRequestContext
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import AbstractToolset
from pydantic_ai.usage import RunUsage, UsageLimits
from pydantic_core import to_json

from ctb_worker.agent import TaskReport, build_planner, build_worker, connected_services
from ctb_worker.company import read_company
from ctb_worker.config import ConfigError, Home, Settings
from ctb_worker.llm import stream
from ctb_worker.notify import Notifier
from ctb_worker.report import build_report, cost, request_text, result_text
from ctb_worker.store import OPEN, Spend, Store, Task
from ctb_worker.text import short
from ctb_worker.web import WebGuard

log = logging.getLogger("ctb_worker")

# How often an idle worker looks for new tasks and decisions.
POLL = 5.0
# A task gets this many runs before it counts as failed.
MAX_TRIES = 2
# A task that the model keeps breaking off counts as failed after this many times in a row.
MAX_STALLS = 10
# Extra steps for checking and correcting a finished task.
REVIEW_STEPS = 10
MAX_PLANNED_AT_ONCE = 3

REVIEW = """\
Before your manager sees this, check it as a demanding colleague would. Is everything there that the task asks for? \
Is every fact supported by a page that you opened? Do the files say what your summary says? Correct what is wrong, \
then hand in again. If nothing is wrong, hand in the same report."""

MAYBE_DONE = """\
Your manager approved this, but you were interrupted while it ran. It may or may not have gone through. \
Find out before you try it again."""


class WorkerStopped(Exception):
    """The worker can't go on until its manager changes something. The message says what."""


class Trouble(Exception):
    """The worker can't go on right now, for a reason that isn't the task."""

    def __init__(self, kind: Literal["setup", "quota", "outage"], error: BaseException) -> None:
        super().__init__(short(f"{type(error).__name__}: {error}", 500))
        self.kind = kind


class BudgetUsedUp(Exception):
    pass


class TaskCancelled(Exception):
    pass


def find_trouble(error: BaseException) -> Trouble | None:
    """What the error says about the models and the setup, or None when the task itself is the problem."""
    if isinstance(error, BaseExceptionGroup):  # Every fallback failed. The one that recovers first counts.
        found = [trouble for each in error.exceptions if (trouble := find_trouble(each))]
        return min(found, key=lambda trouble: ("outage", "quota", "setup").index(trouble.kind), default=None)
    match error:
        case ModelRateLimitError() | ModelUnavailableError() | ModelServerError() | ModelConnectionError():
            return Trouble("outage", error)
        case ModelQuotaExceededError():
            return Trouble("quota", error)
        case ModelAuthenticationError() | ModelNotFoundError() | ModelFeatureUnsupportedError() | ConfigError():
            return Trouble("setup", error)
    return None


class Meter:
    """Turns the growing usage of a conversation into what each step added to it."""

    def __init__(self, usage: RunUsage | None = None) -> None:
        self.last = copy.copy(usage) if usage else RunUsage()

    def added(self, usage: RunUsage) -> Spend:
        last, self.last = self.last, copy.copy(usage)
        return Spend(
            usage.requests - last.requests,
            usage.total_tokens - last.total_tokens,
            float((usage.cost or 0) - (last.cost or 0)),
        )


def task_prompt(task: Task) -> str:
    parts = [f"Your task: {task.brief}" if task.source == "manager" else f"Your task: {task.title}\n\n{task.brief}"]
    if task.source == "duty":
        parts.append("This is one of your regular duties.")
    if task.source == "plan":
        parts.append(f"You planned this yourself, for this goal: {task.origin}")
    if task.summary:
        parts.append(f"You worked on it before. What came of it: {task.summary}\nIts files are still in the workspace.")
    if task.said:
        parts.append(f"Your manager added:\n{task.said}")
    return "\n\n".join(parts)


class Worker:
    def __init__(
        self,
        home: Home,
        settings: Settings,
        store: Store,
        models: list[Model],
        *,
        window: int | None = None,
        notifier: Notifier | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.home = home
        self.settings = settings
        self.store = store
        self.models = models
        self.window = window
        self.notifier = notifier or Notifier()
        self.sleep = sleep
        self.rest_until: datetime | None = None
        self.outages = 0

    # Time

    def now(self) -> datetime:
        return self.store.clock().astimezone(self.settings.tz)

    def today(self) -> datetime:
        """When the current day began, where the worker lives."""
        return self.now().replace(hour=0, minute=0, second=0, microsecond=0)

    # The loop

    async def run(self, *, once: bool = False) -> None:
        """Work until stopped, or with `once` until there is nothing to do right now."""
        for task in self.store.recover():
            log.info("Task %d was interrupted: %s", task.id, short(task.title))
        idle = False
        while True:
            if await self.turn():
                idle = False
                continue
            if once:
                return
            if not idle:
                log.info("Nothing to do right now. Waiting")
                idle = True
            await self.sleep(POLL)

    async def turn(self) -> bool:
        """Do one piece of work. False when there is nothing to do right now."""
        await self._send_report()
        self._add_duties()
        if self.rest_until and self.now() < self.rest_until:
            return False
        if self._budget_used_up():
            await self._rest_until_tomorrow()
            return False
        try:
            if task := self.store.next_task():
                await self._work_on(task)
                worked = True
            else:
                worked = await self._plan()
        except Trouble as trouble:
            await self._handle(trouble)
            return False
        self.outages = 0
        return worked

    # Doing a task

    async def _work_on(self, task: Task) -> None:
        self.store.start(task.id)
        log.info("Task %d: %s", task.id, short(task.title))
        try:
            output, conversation = await self._do(task)
        except asyncio.CancelledError:
            self.store.put_back(task.id)
            raise
        except TaskCancelled:
            log.info("Task %d was cancelled", task.id)
        except BudgetUsedUp:
            self.store.put_back(task.id)
        except UsageLimitExceeded:
            await self._finish(task, "failed", f"Stopped after {self.settings.limits.steps_per_task} steps.")
        except Exception as error:
            await self._break_off(task, error)
        else:
            if isinstance(output, DeferredToolRequests):
                await self._ask(task, output, conversation)
            else:
                state = "done" if output.outcome == "done" else "failed"
                saved = [file for file in self.store.task(task.id).files if self.home.has_result(file)]
                await self._finish(task, state, output.summary, dict.fromkeys([*output.files, *saved]))

    async def _do(self, task: Task) -> tuple[TaskReport | DeferredToolRequests, Conversation]:
        """Run the task to its end or to its next pause, from where it was left."""
        async with AsyncExitStack() as stack:
            toolsets, unreachable = [], []
            for name, toolset in connected_services(self.home, self.settings).items():
                try:
                    await stack.enter_async_context(toolset)
                    toolsets.append(toolset)
                except Exception as error:
                    log.warning("%s can't be reached: %s", name, short(str(error), 200))
                    unreachable.append(name)
            return await self._do_with(task, toolsets, unreachable)

    async def _do_with(
        self, task: Task, toolsets: list[AbstractToolset[Any]], unreachable: list[str]
    ) -> tuple[TaskReport | DeferredToolRequests, Conversation]:
        knowledge = read_company(self.home)
        guard = self._guard(task, knowledge)
        conversation = ConversationTypeAdapter.validate_json(task.conversation) if task.conversation else None
        asked = conversation.deferred_tool_requests if conversation else None
        for name in unreachable:
            if asked and any(call.tool_name.startswith(f"{name}_") for call in asked.approvals):
                raise Trouble("outage", ConnectionError(f"{name} can't be reached, and task {task.id} needs it"))
        agent = build_worker(
            self.home,
            self.settings,
            self.models,
            window=self.window,
            knowledge=knowledge,
            today=self.now().date(),
            guard=guard,
            toolsets=toolsets,
            unreachable=unreachable,
        )
        prompt: str | None = None
        decisions: DeferredToolResults | None = None
        base = task.step_base
        if conversation is None:
            prompt = task_prompt(task)
        else:
            guard.learn_again(conversation.messages)
            if asked:
                decisions = self._decisions(task, asked)
            elif task.message:
                prompt = f"Your manager says:\n{task.message}"
                base = conversation.usage.requests
                self.store.set_step_base(task.id, base)

        steps = base + self.settings.limits.steps_per_task + (REVIEW_STEPS if task.reviewed else 0)
        output, conversation = await self._run(agent, task, prompt, conversation, decisions, steps)
        finished = isinstance(output, TaskReport) and output.outcome == "done"
        if finished and self.settings.review and not task.reviewed:
            self.store.set_reviewed(task.id)
            log.info("  checking the result")
            try:
                return await self._run(agent, task, REVIEW, conversation, None, steps + REVIEW_STEPS)
            except (TaskCancelled, BudgetUsedUp):
                raise
            except Exception as error:
                if find_trouble(error):
                    raise
                # The result is there already. A check that breaks down is no reason to lose it.
                log.warning("  the check broke off: %s", short(f"{type(error).__name__}: {error}", 200))
        return output, conversation

    async def _run(
        self,
        agent: Agent[None, Any],
        task: Task | None,
        prompt: str | None,
        conversation: Conversation | None = None,
        decisions: DeferredToolResults | None = None,
        steps: int | None = None,
    ) -> tuple[Any, Conversation]:
        """Run an agent, and keep every step and what it costs."""
        meter = Meter(conversation.usage if conversation else None)

        async def before_request(ctx: RunContext[None], request: ModelRequestContext) -> ModelRequestContext:
            # Here every tool call has its result, so the task can go on from this point after a crash.
            if task:
                so_far = Conversation(messages=list(ctx.messages), usage=ctx.usage, conversation_id=ctx.conversation_id)
                self.store.save_step(task.id, ConversationTypeAdapter.dump_json(so_far), meter.added(ctx.usage))
                if self.store.state(task.id) != "working":
                    raise TaskCancelled
            if self._budget_used_up():
                raise BudgetUsedUp
            return request

        recorder = {"tool_execute": self._recorder(task)} if task else {}
        with capture_run_conversation() as captured:
            try:
                result = await agent.run(
                    prompt,
                    conversation=conversation,
                    deferred_tool_results=decisions,
                    usage_limits=UsageLimits(request_limit=steps),
                    event_stream_handler=stream,
                    capabilities=[Hooks(before_model_request=before_request, **recorder)],
                )
            finally:
                if captured.conversation:
                    self.store.add_spend(task.id if task else None, meter.added(captured.conversation.usage))
        return result.output, result.conversation

    def _recorder(self, task: Task) -> Callable[..., Awaitable[Any]]:
        """Shows and keeps what the worker does, before it does it."""

        async def around_tool(
            _: RunContext[None], *, call: ToolCallPart, tool_def: ToolDefinition, args: dict[str, Any], handler: Any
        ) -> Any:
            text = f"{call.tool_name} {short(json.dumps(args, ensure_ascii=False, default=str), 100)}"
            log.info("  %s", text)
            number = self.store.add_call(task.id, text)
            try:
                result = await handler(args)
            except (ApprovalRequired, CallDeferred):
                # It has to wait for the manager, and what it waits for is kept as a request.
                self.store.drop_call(number)
                raise
            if call.tool_name in ("write_file", "edit_file"):
                self.store.add_file(task.id, args["path"].removeprefix("./"))
            return result

        return around_tool

    def _guard(self, task: Task, knowledge: str) -> WebGuard:
        """Trust the hosts that the manager named. What the worker planned itself could come from a web page."""
        answers = [request.reply for request in self.store.requests(task.id)]
        duties = [duty.task for duty in self.settings.duties]
        brief = "" if task.source == "plan" else task.brief
        return WebGuard("\n".join([knowledge, brief, task.said, *answers, *duties]), self.settings.web.trusted_hosts)

    async def _finish(
        self, task: Task, state: Literal["done", "failed"], summary: str, files: Iterable[str] | None = None
    ) -> None:
        if not self.store.finish(task.id, state, summary, files):
            log.info("Task %d was cancelled", task.id)
            return
        done = self.store.task(task.id)
        log.info("Task %d is %s (%s)", task.id, state, cost(self.store.spent_on(task.id)))
        if task.source == "manager":
            await self.notifier.send(f"{self.settings.name}: {short(task.title)} is {state}", result_text(done))

    async def _break_off(self, task: Task, error: Exception) -> None:
        """Decide what becomes of a task whose run ended in an error."""
        if trouble := error if isinstance(error, Trouble) else find_trouble(error):
            if trouble.kind == "outage" and task.stalls + 1 >= MAX_STALLS:
                await self._finish(task, "failed", f"Interrupted {MAX_STALLS} times in a row, last by {trouble}")
                return
            self.store.put_back(task.id, stalled=trouble.kind == "outage")
            raise trouble from error
        problem = short(f"{type(error).__name__}: {error}", 500)
        log.error("Task %d broke off. %s", task.id, problem, exc_info=error)
        if task.tries + 1 >= MAX_TRIES:
            await self._finish(task, "failed", f"Broke off {MAX_TRIES} times, last with {problem}")
        else:
            self.store.start_over(task.id, f"It broke off with {problem}")

    # Approvals and questions

    async def _ask(self, task: Task, asked: DeferredToolRequests, conversation: Conversation) -> None:
        questions = [
            (call.tool_call_id, "question", call.tool_name, str(asked.validated_args[call.tool_call_id]["question"]))
            for call in asked.calls
        ]
        approvals = [
            # The checked arguments are what will run. What the model wrote can differ, such as in repeated names.
            (call.tool_call_id, "approval", call.tool_name, to_json(asked.validated_args[call.tool_call_id]).decode())
            for call in asked.approvals
        ]
        saved = ConversationTypeAdapter.dump_json(conversation)
        opened = self.store.wait(task.id, saved, [*questions, *approvals])
        for request in opened:
            text = request_text(request, task)
            log.info("Waiting for you. %s", text)
            await self.notifier.send(f"{self.settings.name} needs you", text)

    def _decisions(self, task: Task, asked: DeferredToolRequests) -> DeferredToolResults:
        """What the manager decided. Each approval counts for one attempt, even if the worker dies during it."""
        decided = self.store.use_decisions(task.id)
        approvals: dict[str, bool | ToolDenied] = {}
        for call in asked.approvals:
            request = decided[call.tool_call_id]
            if not request.approved:
                approvals[call.tool_call_id] = ToolDenied(f"Your manager said no. {request.reply}".strip())
            elif request.used_at:
                approvals[call.tool_call_id] = ToolDenied(MAYBE_DONE)
            else:
                approvals[call.tool_call_id] = True
        answers = {call.tool_call_id: f"Your manager says: {decided[call.tool_call_id].reply}" for call in asked.calls}
        return asked.build_results(approvals=approvals, calls=answers)

    # Work that nobody handed in

    def _add_duties(self) -> None:
        """Add the duties that have come due. After a break each one is added once, not once per missed time."""
        now = self.now()
        for duty in self.settings.duties:
            name = f"duty: {duty.name}"
            last = self.store.moment(name)
            due = croniter(duty.cron, now).get_prev(datetime)
            if last is None:
                self.store.set_moment(name, now)  # A new duty starts with its next time.
            elif due > last:
                self.store.set_moment(name, due)
                if not self.store.duty_open(duty.name):
                    self.store.add_task(f"{duty.name} ({due:%Y-%m-%d})", duty.task, "duty", duty.name)

    async def _plan(self) -> bool:
        """Turn the company's goals into tasks. False when it isn't time for that, or nothing is worth doing."""
        limits, now = self.settings.limits, self.now()
        room = min(MAX_PLANNED_AT_ONCE, limits.own_tasks_per_day - self.store.planned_since(self.today()))
        last = self.store.moment("planned")
        if room <= 0 or (last and now - last < timedelta(hours=limits.plan_every_hours)):
            return False
        log.info("Nothing in the backlog. Planning from the goals")
        try:
            services = list(connected_services(self.home, self.settings))
            agent = build_planner(
                self.settings,
                self.models,
                window=self.window,
                knowledge=read_company(self.home),
                today=now.date(),
                services=services,
            )
            plan, _ = await self._run(agent, None, self._situation(room), steps=5)
        except BudgetUsedUp:
            return False
        except Exception as error:
            if trouble := find_trouble(error):
                raise trouble from error
            log.error("Planning broke off. %s", short(f"{type(error).__name__}: {error}", 500), exc_info=error)
            plan = None
        self.store.set_moment("planned", now)
        if plan is None:
            return False
        known = {task.title.casefold() for task in self.store.tasks([*OPEN, "done", "failed"], limit=200)}
        new = [task for task in plan.tasks if task.title.casefold() not in known][:room]
        for task in new:
            log.info("  planned: %s", short(task.title))
            self.store.add_task(task.title, task.brief, "plan", task.goal)
        if not new:
            log.info("  nothing to do: %s", short(plan.reason, 200))
        return bool(new)

    def _situation(self, room: int) -> str:
        """What the planner needs to know besides the company files."""

        def listed(tasks: list[Task]) -> str:
            return "\n".join(f"- {task.title}: {short(task.summary or task.brief, 300)}" for task in tasks) or "None."

        workspace = self.home.workspace
        files = sorted(str(file.relative_to(workspace)) for file in workspace.rglob("*") if file.is_file())
        return "\n\n".join(
            [
                f"Plan up to {room} tasks.",
                f"Waiting for the manager:\n{listed(self.store.tasks(['waiting']))}",
                f"Finished, latest last:\n{listed(self.store.tasks(['done'], limit=30))}",
                f"Failed, latest last:\n{listed(self.store.tasks(['failed'], limit=10))}",
                f"Cancelled by the manager:\n{listed(self.store.tasks(['cancelled'], limit=10))}",
                "Regular duties:\n" + ("\n".join(f"- {d.name}: {d.task}" for d in self.settings.duties) or "None."),
                "Files in the workspace:\n" + ("\n".join(files[-200:]) or "None."),
            ]
        )

    async def _send_report(self) -> None:
        """Send the daily report once its time has come. It covers everything since the one before."""
        if self.settings.report_at is None:
            return
        now, last = self.now(), self.store.moment("report")
        at = self.settings.report_at
        due = now.replace(hour=at.hour, minute=at.minute, second=0, microsecond=0)
        due = due if due <= now else due - timedelta(days=1)
        if last is None:
            self.store.set_moment("report", now)
        elif last < due:
            self.store.set_moment("report", now)
            if text := build_report(self.store, self.settings, last, now):
                await self.notifier.send(f"{self.settings.name}: daily report", text)

    # Limits and trouble

    def _budget_used_up(self) -> bool:
        spent, limits = self.store.spent(self.today()), self.settings.limits
        return spent.usd >= limits.usd_per_day or 0 < limits.tokens_per_day <= spent.tokens

    async def _tell_once_a_day(self, name: str, title: str, body: str) -> None:
        log.warning("%s. %s", title, body)
        last = self.store.moment(name)
        if last is None or last < self.today():
            self.store.set_moment(name, self.now())
            await self.notifier.send(f"{self.settings.name}: {title}", body)

    async def _rest_until_tomorrow(self) -> None:
        self.rest_until = self.today() + timedelta(days=1)
        spent = cost(self.store.spent(self.today()))
        await self._tell_once_a_day("budget notice", "Today's budget is used up", f"Used: {spent}. Back tomorrow.")

    async def _handle(self, trouble: Trouble) -> None:
        if trouble.kind == "setup":
            await self._tell_once_a_day("setup notice", "I can't work", str(trouble))
            raise WorkerStopped(str(trouble))
        if trouble.kind == "quota":
            self.rest_until = self.now() + timedelta(hours=1)
            await self._tell_once_a_day("quota notice", "The model account has no credit left", str(trouble))
            return
        self.outages += 1
        rest = timedelta(minutes=min(2 ** (self.outages - 1), 30))
        self.rest_until = self.now() + rest
        log.warning("Interrupted. Trying again in %d min. %s", rest.total_seconds() / 60, trouble)
