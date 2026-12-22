"""Synthetic simulators. Training only sees the step callback."""


def environment(domain):
    if domain not in ("panel", "warehouse", "foreign", "grid"):
        raise ValueError("unknown domain")

    # Only the simulator knows the actuator wiring and prerequisites.
    def step(s, a):
        if domain == "foreign":
            a = (a + 3) % 8
        if a < 4:
            return s ^ (1 << a)
        if domain == "grid":
            return s ^ (1 << a) if (s & 3) == a - 4 else s
        gate = a - 4
        mask = 1 << a
        if domain == "warehouse":
            if a == 6:
                gate = 0
            if a == 7:
                mask |= 1 << 5
        return s ^ mask if s & (1 << gate) else s

    return step
