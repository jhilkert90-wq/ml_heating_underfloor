"""
ML Heating Dashboard - Settings component.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from components.live_status import is_entity_key, render_ha_status
from config_schema import FieldMetadata, load_settings_metadata
from settings_service import (
    SettingsServiceError,
    fetch_addon_options,
    load_local_options,
    update_addon_options,
)


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes", "on"}:
            return True
        if lowered in {"false", "0", "no", "off", ""}:
            return False
    return bool(value)


def _clamp_numeric(value: float | int, min_value: float | int, max_value: float | int) -> float | int:
    return max(min_value, min(max_value, value))


def _load_current_options() -> tuple[dict[str, Any], str]:
    try:
        return fetch_addon_options(), "Supervisor API"
    except Exception:
        return load_local_options(), "local fallback"


def _ensure_current_options() -> None:
    if "settings_current_options" not in st.session_state:
        options, source = _load_current_options()
        st.session_state["settings_current_options"] = options
        st.session_state["settings_source"] = source


def _refresh_current_options() -> None:
    options, source = _load_current_options()
    st.session_state["settings_current_options"] = options
    st.session_state["settings_source"] = source
    st.session_state.pop("settings_pending_options", None)
    st.session_state.pop("settings_pending_changes", None)


def _render_field(field: FieldMetadata, value: Any) -> Any:
    widget_key = f"settings_field_{field.key}"
    if field.widget_type == "bool":
        result = st.checkbox(
            field.label,
            value=_coerce_bool(value if value is not None else field.default),
            help=field.description,
            key=widget_key,
        )
        if field.key == "heat_forecast_include_dhw":
            st.caption(field.description)
        return result
    if field.widget_type == "select":
        options = [str(option) for option in field.options]
        # The stored value or the default may be a number, e.g. 4 vs "4".
        current = next(
            (
                str(candidate)
                for candidate in (value, field.default)
                if str(candidate) in options
            ),
            options[0],
        )
        selected = st.selectbox(
            field.label,
            options,
            index=options.index(current),
            help=field.description,
            key=widget_key,
        )
        # Keep the stored type, so that an untouched field is no "change".
        return value if str(value) == selected else selected
    if field.widget_type == "int":
        raw_value = value if value is not None else field.default
        try:
            current = int(raw_value)
        except (TypeError, ValueError):
            current = int(field.default)
        current = int(_clamp_numeric(current, int(field.min_value), int(field.max_value)))
        return st.number_input(
            field.label,
            min_value=int(field.min_value),
            max_value=int(field.max_value),
            value=current,
            step=int(field.step or 1),
            help=field.description,
            key=widget_key,
        )
    if field.widget_type == "float":
        raw_value = value if value is not None else field.default
        try:
            current = float(raw_value)
        except (TypeError, ValueError):
            current = float(field.default)
        current = float(
            _clamp_numeric(current, float(field.min_value), float(field.max_value))
        )
        return st.number_input(
            field.label,
            min_value=float(field.min_value),
            max_value=float(field.max_value),
            value=current,
            step=float(field.step or 0.1),
            help=field.description,
            format="%.4f",
            key=widget_key,
        )
    return st.text_input(
        field.label,
        value="" if value is None else str(value),
        help=field.description,
        type="password" if field.is_secret else "default",
        key=widget_key,
    )


def _build_diff(current_options: dict[str, Any], candidate_options: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in candidate_options.items()
        if current_options.get(key) != value
    }


def _display_value(field: Any, value: Any) -> Any:
    """Value as shown in the review list; secrets are masked."""
    if value and field.is_secret:
        return "••••••"
    return value


def render_settings() -> None:
    """Render grouped settings management page."""
    _ensure_current_options()
    metadata = load_settings_metadata()
    current_options = st.session_state["settings_current_options"]

    st.subheader("⚙️ Settings")
    st.caption(
        "Grouped add-on configuration with English labels and descriptions."
    )

    col1, col2 = st.columns([1, 2])
    with col1:
        if st.button("🔄 Reload current values", width="stretch"):
            _refresh_current_options()
            st.toast("Settings reloaded.", icon="🔄")
            st.rerun()
    with col2:
        st.info(f"Source: {st.session_state['settings_source']}")

    # No st.form: every entry reruns the page, so that the status line below
    # an entity field shows at once whether the entry works.
    candidate_options: dict[str, Any] = {}
    for group in metadata.groups.values():
        group_fields = [
            metadata.fields[key]
            for key in metadata.field_order
            if metadata.fields[key].group.slug == group.slug
        ]
        if not group_fields:
            continue
        with st.expander(group.title, expanded=group.expanded):
            for field in group_fields:
                value = _render_field(
                    field,
                    current_options.get(field.key, field.default),
                )
                candidate_options[field.key] = value
                if is_entity_key(field.key):
                    render_ha_status(str(value or ""))
    review_changes = st.button("Review changes", type="primary")

    if review_changes:
        changes = _build_diff(current_options, candidate_options)
        if not changes:
            st.info("No changes detected.")
            st.session_state.pop("settings_pending_options", None)
            st.session_state.pop("settings_pending_changes", None)
        else:
            pending_options = dict(current_options)
            pending_options.update(changes)
            st.session_state["settings_pending_options"] = pending_options
            st.session_state["settings_pending_changes"] = changes

    pending_options = st.session_state.get("settings_pending_options")
    pending_changes = st.session_state.get("settings_pending_changes")
    if pending_changes and (
        _build_diff(current_options, candidate_options) != pending_changes
    ):
        # A field was edited after the review: ask for a new review.
        st.session_state.pop("settings_pending_options", None)
        st.session_state.pop("settings_pending_changes", None)
        pending_options = pending_changes = None
    if pending_options and pending_changes:
        st.warning("Please review and confirm the changes before saving.")
        for key, new_value in pending_changes.items():
            field = metadata.fields[key]
            st.write(
                f"**{field.label}**  \n"
                f"`{_display_value(field, current_options.get(key))}` → "
                f"`{_display_value(field, new_value)}`"
            )

        confirm_col, cancel_col = st.columns(2)
        with confirm_col:
            if st.button("✅ Save changes", type="primary", width="stretch"):
                try:
                    update_addon_options(pending_options)
                    st.session_state["settings_current_options"] = pending_options
                    st.session_state["settings_source"] = "Supervisor API"
                    st.session_state.pop("settings_pending_options", None)
                    st.session_state.pop("settings_pending_changes", None)
                    st.toast("Settings saved.", icon="✅")
                    st.success(
                        "Add-on options saved successfully. A restart of the add-on may be required."
                    )
                    st.rerun()
                except SettingsServiceError as exc:
                    st.toast(f"Save failed: {exc}", icon="⚠️")
                    st.error(str(exc))
                except Exception as exc:
                    st.toast(f"Save failed: {exc}", icon="⚠️")
                    st.error(f"Save failed: {exc}")
        with cancel_col:
            if st.button("Cancel", width="stretch"):
                st.session_state.pop("settings_pending_options", None)
                st.session_state.pop("settings_pending_changes", None)
                st.rerun()
