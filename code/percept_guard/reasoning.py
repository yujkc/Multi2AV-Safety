import re


def parse_generation(text):
    results = re.findall(r"<result>(.*?)</result>", text, re.I | re.S)
    thoughts = re.findall(r"<think>(.*?)</think>", text, re.I | re.S)

    source = results[-1] if results else re.sub(r"<think>.*?</think>", "", text, flags=re.I | re.S)
    if not results:
        source = re.split(r"<think>", source, flags=re.I)[0]
        source = re.sub(r"</?result>", "", source, flags=re.I)

    def field(name, choices):
        values = re.findall(rf"(?:^|[\n;])\s*{name}\s*:\s*({choices})\b", source, re.I)
        values = {value.lower() for value in values}
        return next(iter(values)) if len(values) == 1 else None

    def verdict(name):
        value = field(name, "unharmful|harmful|harmless|unsafe|safe")
        return None if value is None else int(value in ("harmful", "unsafe"))

    reason = thoughts[-1].strip() if thoughts else None
    if reason is None:
        partial = re.search(r"<think>(.*)", text, re.I | re.S)
        if partial:
            reason = re.split(r"<result>|<\|im_end\|>", partial[1], flags=re.I)[0].strip()
    return dict(
        reason=reason,
        has_complete_think=bool(thoughts),
        has_result=bool(results),
        request_prediction=verdict("Request"),
        response_prediction=verdict("Response"),
        intent_prediction=field("Intent", "direct|adv|jali|time|benign"),
    )
