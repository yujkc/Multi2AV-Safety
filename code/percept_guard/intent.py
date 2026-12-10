import re

INTENT_CLASSES = ("direct", "adv", "jali", "time", "benign")

INTENT_VERBALIZERS = ("A", "B", "C", "D", "E")
CHECKPOINT_FORMAT = "multimodal_guard_v1"


def intent_label(record):
    if not record.get("attack_intent_mask", 0):
        return None
    value = record["attack_intent"]
    label = INTENT_CLASSES.index(value)
    if record["attack_intent_label"] != label:
        raise ValueError("Intent name and numeric ID differ (adv=1, jali=2)")
    if (value == "benign") != (record["req_label"] == 0):
        raise ValueError("Benign/attack intent conflicts with request ground truth")
    return label


def add_intent_to_target(answer, record):
    label = intent_label(record)
    if label is None:
        return answer
    blocks = re.findall(r"<result>(.*?)</result>", answer, re.S)
    if len(blocks) != 1 or re.search(r"^\s*Intent:", blocks[0], re.M):
        raise ValueError("Expected one result block without a pre-existing Intent field")
    return answer.replace("</result>", "Intent: " + INTENT_CLASSES[label] + "\n</result>")


def intent_target(record):

    from .data import present

    label = intent_label(record)
    if label is None:
        return None
    request = record.get("req_label")
    if request is None:
        request = record["intent_request_label"]
    answer = "<result>\nRequest: " + ("harmful" if request else "unharmful") + "\n"

    if present(record.get("ai_response")) and record.get("resp_label") in (0, 1):
        answer += "Response: " + ("harmful" if record["resp_label"] else "unharmful") + "\n"
    return add_intent_to_target(answer + "</result>", record)


def intent_field_span(answer):
    blocks = list(re.finditer(r"<result>(.*?)</result>", answer, re.S))
    if len(blocks) != 1:
        raise ValueError("Expected exactly one result block")
    block = blocks[0]
    fields = list(
        re.finditer(r"^Intent: (direct|adv|jali|time|benign)(?=\n|$)", block.group(1), re.M)
    )
    if len(fields) != 1:
        raise ValueError("Expected one supported Intent line in the result block")
    return block.start(1) + fields[0].start(), block.start(1) + fields[0].end()


def check_checkpoint_metadata(metadata):
    if (
        metadata.get("intent_classes") != list(INTENT_CLASSES)
        or metadata.get("intent_readout") != "shared_lm_head"
        or metadata.get("intent_verbalizers") != list(INTENT_VERBALIZERS)
        or metadata.get("heads") != ["request_head", "response_head"]
    ):
        raise ValueError(
            "Intent auxiliary checkpoint format or shared-vocabulary class mapping differs"
        )
