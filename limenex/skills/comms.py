"""
comms.py — Communications skills for Limenex.

Governed execution functions for outbound messaging actions. Each skill is
obtained via a factory that binds it to a PolicyEngine instance at
application startup.

Skill IDs (reference these in .limenex/policies.yaml):
    comms.send — send a message to a recipient over a channel

Policy guidance:
    String parameters (channel, recipient) support exact-string
    DeterministicPolicy checks using in/not_in operators. This enables
    recipient blocklists, channel allowlists, and similar membership-based
    controls without routing to SemanticPolicy.

    Matching is exact and case-sensitive. Limenex does not parse, normalise,
    or extract components from recipient addresses or channel identifiers
    before comparison. A recipient policy targeting "alice@baddomain.com"
    matches only that exact address — domain-level blocking (matching any
    address at baddomain.com) requires SemanticPolicy or pre-processing the
    recipient before calling the skill.

    For content-based rules (e.g. "do not transmit PII"), use SemanticPolicy
    targeting the text parameter. For structural matching such as domain-level
    blocking, pre-process the value before calling the skill (e.g. extract the
    domain from the recipient address) and use in/not_in on the extracted value.
"""

from __future__ import annotations

from typing import Callable

from limenex.core.engine import PolicyEngine
from limenex.skills._exceptions import UnregisteredExecutorError
from limenex.skills._types import ReturnT

__all__ = [
    "SEND_SKILL_ID",
    "make_send",
]

SEND_SKILL_ID: str = "comms.send"


def make_send(engine: PolicyEngine, registry: dict[str, Callable]) -> Callable:
    """Return a governed send skill bound to engine.

    If the executor can prove the action did not take effect, raise
    ConfirmedNonExecution (limenex.core.engine) from the original error
    to release the SQLite hold. An ambiguous failure, including a timeout
    after dispatch, leaves the hold until expiry.

    Call once at application startup. The returned callable is safe to reuse
    across concurrent async tasks — no shared mutable state.

    Args:
        engine:   The PolicyEngine instance to bind this skill to.
        registry: Mapping of channel name to executor callable.
                  Keys must match the channel strings the agent will pass
                  at call time (e.g. {"email": send_via_email,
                  "sms": send_via_sms, "whatsapp": send_via_whatsapp}).
                  Executors receive (recipient=recipient, text=text).
                  agent_id and channel are never forwarded.
                  Sync and async callables are both supported.

    Returns:
        An async callable with signature:
        send(agent_id, channel, recipient, text) -> ReturnT
    """

    async def send(
        agent_id: str,
        channel: str,
        recipient: str,
        text: str,
    ) -> ReturnT:
        """Governed skill: send a message to a recipient over a channel.

        Evaluates all policies registered under SEND_SKILL_ID before
        dispatching to the executor registered for channel. The executor
        is never called on BLOCK or ESCALATE verdicts.

        Policy dimensions:
            channel (str): Supports exact-string DeterministicPolicy checks
                via in/not_in operators. Example: restrict sending to approved
                channels using DeterministicPolicy(
                    operator="in",
                    values=frozenset({"email", "sms"}),
                    param="channel",
                    breach_verdict="BLOCK",
                ).
                Matching is exact and case-sensitive.

            recipient (str): Supports exact-string DeterministicPolicy checks
                via in/not_in operators. Example: block sending to a known
                set of bad actors using DeterministicPolicy(
                    operator="not_in",
                    values=frozenset({"alice@baddomain.com", "bob@baddomain.com"}),
                    param="recipient",
                    breach_verdict="BLOCK",
                ).
                Matching is exact and case-sensitive — "alice@baddomain.com"
                does NOT match "baddomain.com" in the values set. For
                domain-level blocking, extract the domain before calling the
                skill (e.g. domain = recipient.split("@")[-1]) and pass the
                extracted value as the governed parameter instead.

            text (str): Not a good fit for DeterministicPolicy. Use
                SemanticPolicy for content-based rules (e.g. "do not
                transmit PII or credentials in outbound messages").

            frequency / count: Use a numeric DeterministicPolicy with
                param=None to govern how often send is called
                (e.g. daily outbound message count).

        Usage settles only after the selected executor succeeds.

        Args:
            agent_id:   The agent initiating this send. Used by the engine
                        to resolve and record policy state.
            channel:    Delivery channel (e.g. "email", "sms", "whatsapp").
                        Must match a key in the registry supplied to make_send.
                        Supports exact-string in/not_in policy checks.
                        Never forwarded to the executor.
            recipient:  Destination address or identifier
                        (e.g. "alice@example.com", "+85291234567"). Supports
                        exact-string in/not_in policy checks. Forwarded to
                        the executor. Matching is against the exact string
                        as provided — no domain extraction is performed.
            text:       Message body. Forwarded to the executor. Use
                        SemanticPolicy for content-based governance.

        Returns:
            Whatever the executor returns.

        Raises:
            UnregisteredExecutorError: channel has no entry in the registry
                                       supplied to make_send. Executor was
                                       not called and no state was recorded.
            BlockedError:              Policy verdict is BLOCK. Executor was not called.
            EscalationRequired:        Policy verdict is ESCALATE. Executor was not called.
        """
        arguments = dict(
            agent_id=agent_id, channel=channel, recipient=recipient, text=text
        )

        return await engine._execute(
            SEND_SKILL_ID,
            agent_id,
            arguments,
            None,
            {"BLOCK", "ESCALATE"},
            registry=True,
            route=route,
        )

    def select(selector):
        if selector not in registry:
            raise UnregisteredExecutorError(SEND_SKILL_ID, selector)
        return registry[selector]

    def invoke(executor, owned):
        return executor(recipient=owned["recipient"], text=owned["text"])

    route = engine._bind_route(
        send, SEND_SKILL_ID, "agent_id", "channel", select, invoke
    )
    return send
