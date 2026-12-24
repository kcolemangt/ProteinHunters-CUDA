"""Run one ordinary design campaign with an explicit native backbone prior."""

import argparse
import json

from proteinhunters.native import NativeSession, job_bytes
from proteinhunters.workflows import generate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template-spec", required=True)
    args, command = parser.parse_known_args()
    specification = json.loads(open(args.template_spec).read())

    class ConditionedSession(NativeSession):
        def predict(self, *args, **kwargs):
            document = json.loads(job_bytes(args[0]))
            present = set()
            for entity in document["sequences"]:
                ids = next(iter(entity.values()))["id"]
                present.update(ids if isinstance(ids, list) else [ids])
            current = (
                specification
                if present.intersection(specification["chain_map"])
                else None
            )
            return super().predict(*args, structural_template=current, **kwargs)

    generate.NativeSession = ConditionedSession
    generate.main(command)


if __name__ == "__main__":
    main()
