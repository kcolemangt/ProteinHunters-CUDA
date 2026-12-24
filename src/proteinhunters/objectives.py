"""Shared target contexts and worst-target optimization semantics.

Dual mode assesses the same binder against each antigen independently.
Bispecific mode additionally assesses the complete joint complex. Every context
must pass acceptance; a strong interface cannot hide a weak second interface.
"""

import copy
import math
from dataclasses import asdict, dataclass

import numpy as np

from proteinhunters.constraints import chain_contact_distance, native_token_layout
from proteinhunters.job_spec import binder_strands


@dataclass(frozen=True)
class TargetPlan:
    mode: str = "joint"
    groups: tuple = ()
    interface_distance: float = 8.0

    @classmethod
    def build(cls, job, mode="joint", groups=None, interface_distance=8.0):
        if not math.isfinite(interface_distance) or interface_distance <= 0:
            raise ValueError("Interface distance must be finite and positive")
        if mode not in {"joint", "dual", "bispecific"}:
            raise ValueError("Target objective must be joint, dual or bispecific")
        if mode == "joint":
            if groups:
                raise ValueError(
                    "--target-groups requires dual or bispecific optimization"
                )
            return cls()
        targets = [
            next(iter(e.values()))["id"]
            for e in job["sequences"][len(binder_strands(job)) :]
        ]
        if any(not isinstance(chain, str) for chain in targets) or len(
            set(targets)
        ) != len(targets):
            raise ValueError("Target objectives require unique, single chain IDs")
        selected = (
            tuple(
                tuple(part.strip() for part in group.split("+"))
                for group in groups.split(",")
            )
            if groups
            else tuple((chain,) for chain in targets)
        )
        flat = [chain for group in selected for chain in group]
        if len(selected) < 2 or any(
            not group or any(not chain for chain in group) for group in selected
        ):
            raise ValueError(
                "Dual/bispecific optimization requires at least two nonempty target groups"
            )
        if len(set(flat)) != len(flat) or set(flat) != set(targets):
            raise ValueError("Target groups must cover every target chain exactly once")
        if job.get("constraints"):
            raise ValueError(
                "Use portable --contact/--pocket requirements with multiple target contexts"
            )
        return cls(mode, selected, interface_distance)

    @classmethod
    def from_snapshot(cls, data, job):
        mode = data.get("mode", "joint")
        groups = data.get("groups")
        return cls.build(
            job,
            mode,
            ",".join("+".join(group) for group in groups) if groups else None,
            data.get("interface_distance", 8.0),
        )

    def snapshot(self):
        return asdict(self)

    def present_groups(self, job):
        if not self.groups:
            return []
        present = {next(iter(entity.values()))["id"] for entity in job["sequences"]}
        return [group for group in self.groups if set(group) <= present]

    def distance_groups(self, job, archive, *, ef2):
        """Condition each antigen interface, including the simultaneous complex."""
        groups = self.present_groups(job)
        if not groups:
            return []
        layout = native_token_layout(job, archive, ef2=ef2)
        binder = [
            token for strand in binder_strands(job) for token in layout[strand["id"]][1]
        ]
        return [
            {
                "lower": 0.0,
                "upper": self.interface_distance,
                "weight": 1.0 / len(groups),
                "kind": "target_interface",
                "pairs": [
                    (i, j) for i in binder for chain in group for j in layout[chain][1]
                ],
            }
            for group in groups
        ]

    def contexts(self, job):
        if self.mode == "joint":
            return [("joint", job)]
        result = [("joint", job)] if self.mode == "bispecific" else []
        count = len(binder_strands(job))
        for index, group in enumerate(self.groups):
            context = copy.deepcopy(job)
            context["sequences"] = context["sequences"][:count] + [
                entity
                for entity in context["sequences"][count:]
                if next(iter(entity.values()))["id"] in group
            ]
            present = {next(iter(e.values()))["id"] for e in context["sequences"]}
            if any(
                end[0] not in present
                for bond in context.get("bondedAtomPairs", [])
                for end in bond
            ):
                raise ValueError(
                    "A target context would remove an endpoint of an explicit bond"
                )
            result.append((f"target-{index + 1}", context))
        return result


def reduce_losses(evaluations):
    """Maximum loss with a symmetric subgradient at exact ties."""
    losses = np.asarray([value[0] for value in evaluations], dtype=float)
    if not len(losses) or not np.isfinite(losses).all():
        raise ValueError("Every target context must produce a finite objective")
    worst = float(losses.max())
    indices = np.flatnonzero(losses == worst)
    derivatives = [evaluations[index][1] for index in indices]
    if any(value is None for value in derivatives):
        return worst, None
    return worst, np.mean(derivatives, axis=0)


def score_contexts(
    scorer, worker, job, sequence, output, *, plan, requirements, **kwargs
):
    """Refold all contexts; preserve leaf structures and combine conservative scores."""
    contexts = plan.contexts(job)
    if len(contexts) > 1:
        output.mkdir(parents=True, exist_ok=False)
    results = []
    for name, context in contexts:
        folder = output / name if len(contexts) > 1 else output
        value = dict(scorer(worker, context, sequence, folder, **kwargs))
        target_ids = {
            next(iter(e.values()))["id"]
            for e in context["sequences"][len(binder_strands(context)) :]
        }
        checks = (
            requirements.assess(value["cif"], target_ids)
            if requirements.active
            else {"passed": True, "penalty": 0.0, "checks": []}
        )
        for group in plan.present_groups(context):
            distance = chain_contact_distance(value["cif"], group)
            passed = distance <= plan.interface_distance
            checks["checks"].append(
                {
                    "kind": "target_interface",
                    "chains": list(group),
                    "distance": distance,
                    "maximum": plan.interface_distance,
                    "passed": passed,
                }
            )
            checks["passed"] = checks["passed"] and passed
            checks["penalty"] += max(0.0, distance / plan.interface_distance - 1.0)
        if name == "joint" and plan.mode == "bispecific":
            per_target = value.get("per_target_confidence", {})
            try:
                scores = [
                    max(float(per_target[chain]["iptm"]) for chain in group)
                    for group in plan.groups
                ]
            except (KeyError, TypeError) as error:
                raise ValueError(
                    "Bispecific scoring requires confidence for every joint target"
                ) from error
            if not np.isfinite(scores).all():
                raise ValueError("Nonfinite joint target confidence")
            value["joint_target_iptm"] = scores
            value["iptm"] = min(value["iptm"], min(scores))  # noqa: PLW3301  empty scores must raise
        value.update(
            requirements=checks,
            objective_score=value["iptm"] - requirements.weight * checks["penalty"],
        )
        results.append((name, value))
    primary = next((value for name, value in results if name == "joint"), None)
    if primary is None:
        primary = min(
            (value for _, value in results), key=lambda value: value["objective_score"]
        )
    result = dict(primary)
    result.update(
        iptm=min(value["iptm"] for _, value in results),
        ipsae=min(value["ipsae"] for _, value in results),
        plddt=min(value["plddt"] for _, value in results),
        seconds=sum(value["seconds"] for _, value in results),
        objective_score=min(value["objective_score"] for _, value in results),
        requirements_passed=all(
            value["requirements"]["passed"] for _, value in results
        ),
        target_objective=plan.mode,
        context_scores=dict(results),
    )
    return result
