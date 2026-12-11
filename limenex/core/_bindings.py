"""Process-local executor references for durable pending-call bindings."""

from __future__ import annotations

import hashlib
import json
from uuid import uuid4


def policy_occurrences(skill, definitions):
    """Definitions are ordered (policy type, canonical policy text) pairs."""
    encoded = json.dumps(definitions, separators=(",", ":"), ensure_ascii=True)
    digest = hashlib.sha256(encoded.encode("ascii")).hexdigest()
    return tuple(
        json.dumps([skill, digest, i], separators=(",", ":"))
        for i in range(len(definitions))
    )


class ExecutorBindings:
    def __init__(self):
        self._routes = {}

    @staticmethod
    def local_id():
        return "local:" + uuid4().hex

    def register(self, skill, binding_id, selector, factory, executor):
        key = (skill, binding_id, selector)
        prior = self._routes.setdefault(key, (factory, executor))
        if prior[0] is not factory or prior[1] is not executor:
            raise ValueError("Conflicting live executor binding.")

    def verify(self, skill, binding_id, selector, factory, current_executor):
        route = self._routes.get((skill, binding_id, selector))
        if route is None or route[0] is not factory or route[1] is not current_executor:
            raise ValueError("Missing or changed executor binding.")
        return route[1]


class CallRoute:
    def __init__(self, skill, signature, agent_param, selector_param, select, invoke):
        self.skill = skill
        self.signature = signature
        self.agent_param = agent_param
        self.selector_param = selector_param
        self.select = select
        self.invoke = invoke
        self.local_ids = {}
        self.durable_ids = {}

    def selector(self, arguments):
        return arguments[self.selector_param] if self.selector_param else None
