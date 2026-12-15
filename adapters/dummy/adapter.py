"""Dummy adapter: answers without any model, to test the runner end to end.

params:
  strategy: "first" (option 0) or "random" (seeded by `seed` and the question id)
  open_answer: text answered for open-ended questions
  sleep_s: seconds to wait per question
  Failure injection, by question id:
  pipeline_error_ids: raise an error
  unparsed_ids: return output that can't be mapped to an answer
  infra_error_once_ids: fail with an infrastructure error the first time only
"""

import json
import random
import time

import adapter_kit as kit


class DummyAdapter(kit.Adapter):
    def setup(self, job):
        self.params = job.params
        self.marker = job.artifacts_dir / "dummy_infra_failed.json"

    def answer(self, question):
        qid = question["id"]
        delay = float(self.params.get("sleep_s", 0))
        if delay:
            time.sleep(delay)
        if qid in self.params.get("pipeline_error_ids", []):
            raise ValueError("dummy pipeline error")
        if qid in self.params.get("infra_error_once_ids", []) and self._fail_once(qid):
            raise kit.InfraError("dummy connection failure")
        if qid in self.params.get("unparsed_ids", []):
            return kit.Answer(raw_output="I am not sure.", prediction=None)

        if question["type"] == "open_ended":
            text = str(self.params.get("open_answer", "dummy"))
            return kit.Answer(raw_output=text, prediction=text, tokens={"input": 0, "output": 0})
        if self.params.get("strategy", "first") == "random":
            rng = random.Random("%s-%s" % (self.params.get("seed", 0), qid))
            choice = rng.randrange(len(question["options"]))
        else:
            choice = 0
        return kit.Answer(raw_output="Answer: %d" % choice, prediction=choice, tokens={"input": 0, "output": 0})

    def _fail_once(self, qid):
        failed = json.loads(self.marker.read_text(encoding="utf-8")) if self.marker.exists() else []
        if qid in failed:
            return False
        self.marker.write_text(json.dumps(failed + [qid]), encoding="utf-8")
        return True


if __name__ == "__main__":
    kit.main(DummyAdapter())
