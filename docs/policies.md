# Stateful policy fields

Use an amount limit for “how much?” and a velocity count for “how many
calls?”. This rule allows up to $50 of spend per agent in a sliding
24-hour window and at most ten spend calls in one hour. Either breach
blocks the call before dispatch.

```yaml
finance.spend:
  policies:
    - type: deterministic
      dimension: spend_usd
      operator: lte
      value: 50
      param: amount_usd
      breach_verdict: BLOCK
      window: 24h
      velocity_count: 10
      velocity_window: 1h
```

`lte` makes the amount ceiling inclusive. A zero-dollar call still uses
a call slot. To share the budget across workers, submit governed calls
with the same application-controlled `agent_id`, for example `"org"`,
and use the same local SQLite database. Different agent IDs have
separate budgets.

| Optional field | When omitted | Meaning |
| --- | --- | --- |
| `window` | Lifetime amount accounting | How far back to count usage for the amount check. |
| `velocity_count` | No velocity check | Maximum calls in the velocity window; must be a positive integer. |
| `velocity_window` | `window` if set, otherwise `1h` | Lookback for the count check. An explicit value requires `velocity_count`. |
| `reservation_ttl_seconds` | 300 seconds if no applicable rule sets it | Lifetime of an execution hold, not a usage window. The shortest explicit execution TTL applies. |
| `escalation_ttl_seconds` | 86400 seconds | Lifetime of the pending request created by the triggering escalation. |

The first four fields apply only to stateful numeric deterministic
policies. `escalation_ttl_seconds` can also be set on a semantic or
stateless rule that escalates. Omit an unused field rather than setting
it to `null`.

Use a positive whole number followed by `s`, `m`, `h`, or `d` for
a duration, for example `30s` or `7d`. Zero, fractions, and unknown
suffixes are invalid. TTLs are integer seconds, not duration strings.
Durations and TTLs must not exceed 2,147,483,647 seconds. Validate the
policy file with `python -m limenex validate policies.yaml`.

Windows use UTC admission time and cover `(now - window, now]`: an
admission exactly at the lower boundary is outside; one at `now` is
inside. Settlement does not restart the clock. A live hold can age out
of a short window before its TTL, while still counting for a lifetime
check. A dimension name such as `4h_spend` alone does not create a
window; specify `window: 4h`.

See [stateful governance](stateful.md) for what happens after admission
and [state stores](state-store.md) for custom-store requirements.
