"""Streamlit entry point for the local Bird CBIR demo."""
from hashlib import sha256
import os
from pathlib import Path

from bird_cbir.real_inputs import media_path
from bird_cbir.real_runtime import load_approved_real, strict_json as read_json
from bird_cbir.search import SearchEngine

import streamlit as st

from bird_cbir.demo import DEGRADED, FIXTURE, FIXTURE_V2, SCENARIOS, resolve_media, run_demo, strict_json
from bird_cbir.models import Problem, SearchResult, Upload
from bird_cbir.query import MAX_UPLOAD_BYTES, PillowImageDecoder

GROUP_NAMES = {"hsv": "HSV", "lbp": "LBP", "hu": "Hu Moments", "morphology": "Tỷ lệ mỏ/đầu"}
PROFILES = {"B0": "B0 · HSV", "FUSION4": "FUSION4 · Bốn nhóm"}
PROFILES_V2 = {"B0_V2": "B0_V2 · HSV", "FUSION4_GLCM_V2": "FUSION4_GLCM_V2 · GLCM"}


def show_image(uri, data, label, *, fixture=FIXTURE, media_root=None, expected_hash=None):
    if media_root is None:
        image = resolve_media(uri, data, fixture=fixture)
    else:
        try:
            path = media_path(media_root, uri)
            image = path.read_bytes() if path.stat().st_size <= MAX_UPLOAD_BYTES else None
            if image is not None and sha256(image).hexdigest() != expected_hash:
                image = None
        except (OSError, ValueError):
            image = None
    decoded = PillowImageDecoder().decode(image) if image is not None and len(image) <= MAX_UPLOAD_BYTES else None
    if decoded is None or isinstance(decoded, Problem):
        st.warning(f"Ảnh không khả dụng · {label}")
    else:
        st.image(decoded.image, caption=label, width="stretch")


def show_hits(result, data, fixture, media_root=None):
    st.subheader("Top 5 tương đồng")
    if result.coverage_mode == "DEGRADED":
        st.warning(f"Suy giảm tự động · {result.requested_profile} → {result.effective_profile} · {result.degradation_reason}")
    st.caption(f"{result.mode} · {result.snapshot_id} · {result.feature_version} · {' / '.join(result.active_groups)}")
    stats = st.columns(3)
    stats[0].metric("Đã duyệt", result.counts["scanned"])
    stats[1].metric("Đã chấm", result.counts["scored"])
    stats[2].metric("Bị loại", sum(result.counts["excluded"].values()))
    if result.counts["excluded"]:
        st.dataframe([{"Mã loại": key, "Số bản ghi": value}
                      for key, value in result.counts["excluded"].items()], hide_index=True)
    if result.status == "INSUFFICIENT_CANDIDATES":
        st.info(f"Không đủ năm ứng viên hợp lệ. Trả về {len(result.hits)} kết quả.")
    if not result.hits:
        return
    for column, hit, trace_row in zip(st.columns(len(result.hits)), result.hits, result.trace.candidates, strict=True):
        with column:
            st.markdown(f"**#{hit.rank} · {hit.image_id}**")
            show_image(hit.image_uri, data, hit.image_id, fixture=fixture, media_root=media_root,
                       expected_hash=trace_row["reference"].content_sha256)
            st.metric("Điểm", format(hit.score, ".6f"))
            species = trace_row["reference"].metadata.get("species_name") or trace_row["reference"].species_label
            if species:
                st.caption(species)


def group_rows(order, raw_query, raw_reference, term):
    return [
        {
            "Thành phần": label,
            "Query gốc": raw_query.values[i] if raw_query.values else None,
            "Tham chiếu gốc": raw_reference.values[i] if raw_reference.values else None,
            "Query đã chuẩn bị": term["query_prepared"][i] if term else None,
            "Tham chiếu đã chuẩn bị": term["reference_prepared"][i] if term else None,
        }
        for i, label in enumerate(order)
    ]


def show_analysis(result, spec, data, fixture):
    st.subheader("Phân tích đặc trưng")
    st.download_button("Tải SearchResult JSON", strict_json(result), "search-result.json",
                       "application/json", on_click="ignore")
    st.download_button("Tải QueryTrace JSON", strict_json(result.trace), "query-trace.json",
                       "application/json", on_click="ignore")
    with st.expander("Ảnh sau tiền xử lý"):
        roi = result.trace.query.preprocessed_uri
        if roi:
            show_image(roi, data, "ROI MOCK của truy vấn", fixture=fixture)
        else:
            st.info("Trace không có ảnh sau tiền xử lý.")
    if not result.hits:
        st.info("Chưa có ứng viên để phân tích.")
        return
    index = st.selectbox(
        "Kết quả cần phân tích", list(range(len(result.hits))),
        format_func=lambda i: f"#{result.hits[i].rank} · {result.hits[i].image_id}",
        key=f"result-{result.query_id}",
    )
    candidate = result.trace.candidates[index]
    st.metric("Tổng điểm", format(candidate["score"], ".9f"))
    terms = candidate["group_terms"]
    group_names = {**GROUP_NAMES, "glcm": "GLCM"}
    st.dataframe([{
        "Nhóm": group_names[group], "Metric": term["metric"], "τ": term["tau"],
        "Khoảng cách": term["distance"], "Điểm thành phần": term["score"],
        "Trọng số gốc": term["raw_weight"], "Trọng số hiệu dụng": term["normalized_weight"],
        "Mức đóng góp": term["contribution"],
    } for group, term in terms.items()], hide_index=True)
    for group in spec.groups:
        label = group_names[group]
        raw_query = result.trace.query.groups[group]
        raw_reference = candidate["reference"].groups[group]
        term = terms.get(group)
        group_spec = spec.groups[group]
        with st.expander(label, expanded=group == "hsv"):
            st.caption(f"Encoding · {group_spec.encoding}")
            if term is None:
                st.info("Nhóm không tham gia chấm điểm trong lượt này.")
            for side, value in (("Query", raw_query), ("Tham chiếu", raw_reference)):
                if value.state != "OK":
                    st.warning(f"{side} · {value.state} · {value.reason}")
            rows = group_rows(group_spec.component_order, raw_query, raw_reference, term)
            if term and group == "glcm":
                norm = term["normalization"]
                st.caption(f"Scaler · {norm['normalizer']} · {norm['levels']} mức xám")
                for item, bounds, weight in zip(rows, norm["bounds"], norm["weights"], strict=True):
                    item["Cận dưới"], item["Cận trên"] = bounds
                    item["Trọng số nội bộ"] = weight
            if term and group in ("hsv", "lbp", "glcm"):
                st.bar_chart(rows, x="Thành phần", y=["Query đã chuẩn bị", "Tham chiếu đã chuẩn bị"],
                             stack=False, color=["#117768", "#ce7950"], height=230)
            st.dataframe(rows, hide_index=True)



def show_architecture():
    st.subheader("Kiến trúc truy hồi ảnh")
    nodes = ("Upload", "Decode", "Snapshot + Extractor", "Validate", "Fusion", "Exact Top 5", "Trace")
    flow = '<span aria-hidden="true">→</span>'.join(f'<b>{node}</b>' for node in nodes)
    st.markdown(f'<div class="cbir-flow" aria-label="Luồng truy vấn">{flow}</div>', unsafe_allow_html=True)
    st.table([
        {"Module": "Query processor", "Đầu vào": "Bytes JPEG/PNG", "Đầu ra": "QueryInput đã giải mã và SHA‑256"},
        {"Module": "FeatureRepository", "Đầu vào": "Feature version", "Đầu ra": "Snapshot và FeatureSpec"},
        {"Module": "FeatureExtractor", "Đầu vào": "QueryInput và FeatureSpec", "Đầu ra": "QueryFeatures hoặc Problem"},
        {"Module": "Validate + Similarity", "Đầu vào": "Query và record", "Đầu ra": "Vector đã kiểm, khoảng cách và điểm"},
        {"Module": "Fusion + Exact Top 5", "Đầu vào": "Điểm của nhóm active", "Đầu ra": "Điểm tổng hợp và danh sách xếp hạng"},
        {"Module": "Trace + UI", "Đầu vào": "Chứng cứ từ lượt chấm", "Đầu ra": "Bảng, biểu đồ và JSON"},
    ])
    st.markdown("**MOCK** dùng ảnh minh họa và vector cố định theo SHA‑256. **REAL** cần repository, extractor và FeatureSpec đã xác nhận. Khi thiếu adapter, REAL trả `INTEGRATION_REQUIRED`.")


def search_real(upload, profile, config_path):
    if upload is None or not config_path:
        return Problem("REAL", "INTEGRATION_REQUIRED", "Cần cấu hình REAL đã duyệt và ảnh truy vấn."), None, None
    try:
        path = Path(config_path).resolve(strict=True)
        config = read_json(path)
        def resolve(key):
            return (path.parent / config[key]).resolve(strict=True)

        root = resolve("media_root")
        if "handoff" in config:
            from bird_cbir.handoff_runtime import load_handoff
            approved = load_handoff(config, path, root)
            return SearchEngine(mode="REAL", approved_real=approved).search(upload, profile), approved.prepared.spec, root
        approved = load_approved_real(
            approval=read_json(resolve("receipt")), candidate=resolve("candidate"),
            sqlite=resolve("sqlite"), gallery_manifest=root / "gallery_manifest.csv",
            extraction_manifest=resolve("extraction_manifest"), profiles=resolve("profiles"),
        )
    except (OSError, ValueError, KeyError, TypeError, ImportError) as error:
        return Problem("REAL", "INTEGRATION_REQUIRED", str(error)), None, None
    return SearchEngine(mode="REAL", approved_real=approved).search(upload, profile), approved.prepared.spec, root


def main():
    st.set_page_config(page_title="Tra cứu ảnh chim", page_icon="🪶", layout="wide")
    st.markdown("""<style>
        .stMainBlockContainer {max-width: 1160px; padding-top: 3.1rem;}
        div[data-testid="stMetric"] {border: 1px solid #d6e5df; border-radius: 12px; padding: 12px 15px;}
        div[data-testid="stImage"] img {border-radius: 10px;}
        div[data-testid="stTabs"] [role="tab"] {padding: 0 15px;}
        .cbir-flow {display:flex; flex-wrap:wrap; gap:10px; align-items:center; margin: 12px 0 24px;}
        .cbir-flow b {border:1px solid #c3ddd2; border-radius:8px; padding:9px 14px; background:#edf4ee;}
        .cbir-mode {display:inline-block; border-radius:20px; padding:4px 13px;
                    background:#deeee6; color:#125046; font-weight:700; letter-spacing:.06em;}
    </style>""", unsafe_allow_html=True)
    st.title("Tra cứu ảnh chim tương đồng")
    mode = st.radio("Chế độ chạy", ["MOCK", "REAL"], horizontal=True)
    st.markdown(f'<span class="cbir-mode">{mode}</span>', unsafe_allow_html=True)
    st.caption("MOCK dùng ảnh và vector minh họa đã đăng ký." if mode == "MOCK" else
               "REAL dùng cấu hình và bộ dữ liệu đã duyệt.")
    search_tab, result_tab, analysis_tab, architecture_tab = st.tabs(
        ["Tìm kiếm", "Kết quả", "Phân tích", "Kiến trúc"])
    real_config = os.environ.get("BIRD_CBIR_REAL_CONFIG")
    with search_tab:
        controls, preview = st.columns([3, 2], gap="large")
        with controls:
            st.subheader("Ảnh truy vấn")
            source = st.radio("Nguồn ảnh", ["Ảnh mẫu MOCK", "Tải ảnh lên"], horizontal=True, disabled=mode == "REAL")
            file = st.file_uploader("Ảnh JPEG hoặc PNG", type=["jpg", "jpeg", "png"], max_upload_size=10) if (
                source == "Tải ảnh lên" or mode == "REAL"
            ) else None
            contract = st.radio("Bộ đặc trưng", ("MOCK v1", "MOCK-V2"), horizontal=True, disabled=mode == "REAL")
            v2 = mode == "MOCK" and contract == "MOCK-V2"
            fixture = FIXTURE_V2 if v2 else FIXTURE
            profiles = PROFILES_V2 if v2 or mode == "REAL" else PROFILES
            if mode == "REAL" and real_config and Path(real_config).name == "real-a01a08.json":
                profiles = {"B0_A01A08": "B0_A01A08 · HSV", "FUSION4_A01A08": "FUSION4_A01A08 · Bốn nhóm"}
            scenarios = tuple(case for case in SCENARIOS if case != DEGRADED) if v2 else SCENARIOS
            if v2:
                st.caption("MOCK-V2 · PROVISIONAL · ảnh và vector tổng hợp")
            scenario = st.selectbox("Kịch bản MOCK", scenarios, disabled=mode == "REAL")
            profile = st.selectbox("Cấu hình truy vấn", list(profiles), format_func=profiles.get)
            if scenario == DEGRADED and mode == "MOCK":
                st.caption("Kịch bản dùng cùng ảnh mẫu, mô phỏng extractor thiếu mốc hình thái. Chọn FUSION4 để xem hạ cấp.")
            sample = resolve_media("mock://media/query.png", b"", fixture=fixture) if source == "Ảnh mẫu MOCK" and mode == "MOCK" else None
            data = (sample or b"") if file is None else file.getvalue()
            filename = file.name if file else "query.png"
            key = (mode, contract, source, scenario, profile, sha256(data).hexdigest(), real_config)
            saved = st.session_state.get("search_run")
            if saved is not None and saved[0] != key:
                del st.session_state["search_run"]
                saved = None
            if st.button("Tìm kiếm Top 5", type="primary", disabled=not data and file is None and mode == "MOCK"):
                upload = Upload(filename, file.type if file else "image/png", data)
                with st.spinner("Đang duyệt snapshot…"):
                    if mode == "REAL":
                        result, spec, media_root = search_real(upload if data else None, profile, real_config)
                    else:
                        result, spec = run_demo(mode, scenario, upload, profile)
                        media_root = None
                saved = (key, result, spec, media_root)
                st.session_state["search_run"] = saved
        with preview:
            if data and len(data) <= MAX_UPLOAD_BYTES:
                decoded = PillowImageDecoder().decode(data)
                if isinstance(decoded, Problem):
                    st.warning("Không xem trước được ảnh này.")
                else:
                    st.image(decoded.image, caption="Xem trước ảnh truy vấn", width="stretch")
            elif mode == "MOCK":
                st.info("Chọn ảnh mẫu hoặc tải ảnh để xem trước.")
        if saved is not None:
            if isinstance(saved[1], Problem):
                st.error(f"{saved[1].mode} · {saved[1].code} · {saved[1].message}")
            else:
                st.success("Đã hoàn tất truy vấn. Xem tab Kết quả hoặc Phân tích.")

    result = saved[1] if saved else None
    with result_tab:
        if isinstance(result, SearchResult):
            show_hits(result, data, fixture, saved[3] if len(saved) > 3 else None)
        else:
            st.info("Chạy truy vấn hợp lệ để xem kết quả.")
    with analysis_tab:
        if isinstance(result, SearchResult):
            show_analysis(result, saved[2], data, fixture)
        else:
            st.info("Chạy truy vấn hợp lệ để xem phân tích và tải JSON.")
    with architecture_tab:
        show_architecture()


if __name__ == "__main__":
    main()

