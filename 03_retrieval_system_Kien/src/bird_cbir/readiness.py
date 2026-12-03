"""Check exported samples against the declared contract without a datastore."""
from hashlib import sha256
from pathlib import Path

from .canonical_features import MOCK_V2_FEATURE_VERSION, canonical_spec_issues
from .fusion import FALLBACK_STATES, PROFILE_GROUPS, PROFILES_BY_CONTRACT
from .models import FeatureRecord, FeatureSpec, FeatureState, FeatureValue, GroupSpec, Problem, QueryFeatures
from .validators import spec_issue, validate_bundle


def _spec(payload):
    return FeatureSpec(**{**{k: v for k, v in payload.items() if k != "kind"},
                          "groups": {k: GroupSpec(**v) for k, v in payload["groups"].items()}})


def _bundle(payload, dto):
    return dto(**{**{k: v for k, v in payload.items() if k != "kind"},
                  "groups": {k: FeatureValue(**v) for k, v in payload["groups"].items()}})


def inspect_samples(schema, gallery, query, extractor_spec, media_root: Path, *, profile="B0"):
    """Structural, numerical and local media checks for a versioned exported sample."""
    from jsonschema import Draft202012Validator

    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    issues = []
    effective = profile if isinstance(profile, str) and profile in PROFILE_GROUPS else None
    active = PROFILE_GROUPS.get(effective, ())
    parity = {"status": "UNVERIFIED", "matched_ids": []}
    if effective is None:
        issues.append({"scope": "profile", "code": "INVALID_PROFILE"})
    for name, payload, kind in (("gallery", gallery, "GallerySnapshot"),
                                ("query", query, "QueryFeatures"),
                                ("extractor_spec", extractor_spec, "FeatureSpec")):
        if not isinstance(payload, dict) or payload.get("kind") != kind or not validator.is_valid(payload):
            issues.append({"scope": name, "code": "SCHEMA_INVALID"})
    mode = "UNVERIFIED"
    canonical = {"status": "UNVERIFIED", "reference": None}
    if not issues:
        spec, extractor = _spec(gallery["spec"]), _spec(extractor_spec)
        mode = "MOCK" if spec.feature_version.startswith("mock-") else "REAL"
        if profile not in PROFILES_BY_CONTRACT.get(spec.contract_version, {}):
            issues.append({"scope": "profile", "code": "VERSION_MISMATCH"})
            active = ()
            effective = None
        for scope, contract, version in (
            ("gallery", gallery["contract_version"], spec.feature_version),
            ("query", query["contract_version"], query["feature_version"]),
            ("extractor_spec", extractor.contract_version, extractor.feature_version),
        ):
            if (contract, version) != (spec.contract_version, spec.feature_version):
                issues.append({"scope": scope, "code": "VERSION_MISMATCH"})
        if issues:
            active = ()
            effective = None

    if not issues:
        layout_findings = [
            {"scope": scope, **finding}
            for scope, descriptor in (("gallery", spec), ("extractor_spec", extractor))
            for finding in canonical_spec_issues(descriptor)
        ]
        if spec.contract_version == 1:
            canonical["status"] = "NOT_APPLICABLE"
        else:
            registered = spec.feature_version == MOCK_V2_FEATURE_VERSION
            canonical = {
                "status": "FAIL" if layout_findings else "PASS" if registered else "UNVERIFIED",
                "reference": MOCK_V2_FEATURE_VERSION if registered else None,
            }
            issues.extend(layout_findings)
        for name, spec_value in (("gallery", spec), ("extractor", extractor)):
            issue = spec_issue(spec_value)
            if issue:
                issues.append({"scope": name, "code": issue})
        for name, spec_value in (("gallery", spec), ("extractor_spec", extractor)):
            if not spec_value.preprocessing:
                issues.append({"scope": name, "code": "PREPROCESSING_METADATA_REQUIRED"})
            for group_name, entry in spec_value.groups.items():
                if not entry.definition:
                    issues.append({"scope": name, "group": group_name, "code": "FEATURE_DEFINITION_REQUIRED"})
        if spec != extractor:
            issues.append({"scope": "extractor_spec", "code": "SPEC_MISMATCH"})
        seen = set()
        rows = [_bundle(row, FeatureRecord) for row in gallery["records"]]
        if not rows:
            issues.append({"scope": "gallery", "code": "EMPTY_GALLERY_SAMPLE"})
        for row in rows:
            if row.image_id in seen:
                issues.append({"scope": row.image_id, "code": "DUPLICATE_ID"})
            seen.add(row.image_id)
        expected_media = media_root.resolve()
        query_row = _bundle(query, QueryFeatures)
        validated_query = validate_bundle(query_row, spec, mode=mode)
        if effective == "FUSION4" and not isinstance(validated_query, Problem):
            morphology = validated_query.groups["morphology"]
            if morphology.state in FALLBACK_STATES and all(
                validated_query.groups[name].state == FeatureState.OK for name in PROFILE_GROUPS["FUSION3"]
            ):
                effective = "FUSION3"
                active = PROFILE_GROUPS[effective]
        for row in (query_row, *rows):
            scope = getattr(row, "image_id", query["query_id"])
            normalized = validated_query if row is query_row else validate_bundle(row, spec, mode=mode)
            if isinstance(normalized, Problem):
                issues.append({"scope": scope, "code": normalized.code})
            else:
                for name, group in normalized.groups.items():
                    if group.state == FeatureState.INVALID:
                        issues.append({"scope": scope, "group": name, "code": group.reason})
                    elif name in active and group.state != FeatureState.OK:
                        issues.append({"scope": scope, "group": name, "code": "REQUIRED_FEATURE_UNAVAILABLE",
                                       "state": group.state, "reason": group.reason})
                if isinstance(row, FeatureRecord) and row.content_sha256 is not None and (
                    row.content_sha256 == query_row.content_sha256 and not isinstance(validated_query, Problem)
                ):
                    comparable = all(
                        normalized.groups[name].state == validated_query.groups[name].state == FeatureState.OK
                        for name in active
                    )
                    if comparable:
                        parity["matched_ids"].append(row.image_id)
                        if any(normalized.groups[name].prepared != validated_query.groups[name].prepared for name in active):
                            parity["status"] = "FAIL"
                            issues.append({"scope": scope, "code": "SAME_IMAGE_VECTOR_MISMATCH"})
                        elif parity["status"] != "FAIL":
                            parity["status"] = "PASS"
            uri = row.image_uri
            prefix = "mock://media/"
            name = uri[len(prefix):] if mode == "MOCK" and uri.startswith(prefix) else uri
            relative = Path(name)
            try:
                path = (expected_media / relative).resolve()
                if relative.is_absolute() or ":" in name or not path.is_relative_to(expected_media) or not path.is_file():
                    raise ValueError("Non-local or missing media")
                if row.content_sha256 is not None and sha256(path.read_bytes()).hexdigest() != row.content_sha256:
                    issues.append({"scope": scope, "code": "MEDIA_HASH_MISMATCH"})
            except (OSError, RuntimeError, ValueError):
                issues.append({"scope": scope, "code": "MEDIA_NOT_RESOLVED"})
    status = "CONTRACT_SAMPLE_FAIL" if issues else (
        "CONTRACT_SAMPLE_UNVERIFIED"
        if canonical["status"] == "UNVERIFIED" or (mode == "REAL" and parity["status"] == "UNVERIFIED")
        else "CONTRACT_SAMPLE_PASS"
    )
    return {"mode": mode, "scope": "exported contract sample only", "status": status,
            "requested_profile": profile, "effective_profile": effective, "active_groups": list(active),
            "same_image_parity": parity, "canonical_spec": canonical, "issues": issues}
