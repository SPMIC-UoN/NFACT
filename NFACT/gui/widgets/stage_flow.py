"""
Pipeline stage execution flow bar with flat stage toggles and arrow connectors.
"""

from dataclasses import dataclass
import tkinter as tk
from typing import Any, Callable, Optional


@dataclass
class StageSpec:
    """Specification for an execution stage pill.

    Usage
    -----
    spec = StageSpec(key="pp", title="1. Pre-process", subtitle="nfact_pp", state="enabled")
    """

    key: str
    title: str
    subtitle: str
    state: str = "enabled"
    locked: bool = False


class StageFlowBar(tk.Canvas):
    """Canvas component rendering four pipeline execution stages as interactive pills.

    Usage
    -----
    flow_bar = StageFlowBar(parent_frame, stages=specs, on_toggle=handle_stage_toggle)
    """

    def __init__(
        self,
        parent_container: tk.Widget,
        stages: list[StageSpec],
        on_toggle: Callable[[str, bool], None],
        theme_manager: Optional[Any] = None,
        height: int = 44,
    ) -> None:
        """Initialize pipeline stage flow bar.

        Parameters
        ------------
        parent_container: tk.Widget
            Parent Tkinter container.
        stages: list[StageSpec]
            List of stage pill specifications.
        on_toggle: Callable[[str, bool], None]
            Callback invoked when a stage is toggled with (stage_key, is_enabled).
        theme_manager: Optional[Any]
            ThemeManager for color synchronization. Defaults to None.
        height: int
            Canvas height in pixels. Defaults to 44.

        Returns
        --------
            None: None object
                Initializes canvas and binds redraw on resize.
        """
        super().__init__(
            parent_container,
            height=height,
            highlightthickness=0,
            borderwidth=0,
            bg="#F7F7F7",
            cursor="hand2",
        )
        self.stages = stages
        self.on_toggle = on_toggle
        self.theme_manager = theme_manager
        self.pill_regions: list[tuple[float, float, float, float, StageSpec]] = []

        self.bind("<Configure>", lambda event_obj: self.redraw())
        self.bind("<Button-1>", self._on_canvas_click)

        if self.theme_manager is not None:
            self.theme_manager.register_widget(self, self.apply_palette)

        self.redraw()

    def set_state(self, stage_key: str, state_value: str) -> None:
        """Update the visual state of a specific stage pill.

        Parameters
        ------------
        stage_key: str
            Stage identifier key (e.g. "pp", "decomp", "qc", "dr").
        state_value: str
            New state name ('enabled', 'skipped', 'locked', 'running', 'done').

        Returns
        --------
            None: None object
                Updates stage spec and redraws.
        """
        for stage_spec in self.stages:
            if stage_spec.key == stage_key:
                stage_spec.state = state_value
                break
        self.redraw()

    def get_state(self, stage_key: str) -> str:
        """Get the current state string of a stage pill.

        Parameters
        ------------
        stage_key: str
            Stage identifier key.

        Returns
        --------
            str: stage state
                Current state name string.
        """
        for stage_spec in self.stages:
            if stage_spec.key == stage_key:
                return stage_spec.state
        return "enabled"

    def _on_canvas_click(self, event_obj: tk.Event) -> None:
        """Handle mouse click to toggle enabled / skipped states.

        Parameters
        ------------
        event_obj: tk.Event
            Tkinter click event.

        Returns
        --------
            None: None object
                Toggles non-locked stages and invokes callback.
        """
        click_x = float(event_obj.x)
        click_y = float(event_obj.y)

        for left_x, top_y, right_x, bottom_y, spec in self.pill_regions:
            if left_x <= click_x <= right_x and top_y <= click_y <= bottom_y:
                if spec.locked:
                    return

                new_enabled = spec.state != "enabled"
                spec.state = "enabled" if new_enabled else "skipped"
                self.redraw()
                self.on_toggle(spec.key, new_enabled)
                return

    def apply_palette(self, palette_tokens: Any) -> None:
        """Update background color and trigger redraw on theme switch.

        Parameters
        ------------
        palette_tokens: Any
            Color palette tokens object or mapping.

        Returns
        --------
            None: None object
                Updates canvas background and redraws.
        """
        bg_surface = (
            palette_tokens["bg_surface"]
            if "bg_surface" in palette_tokens
            else getattr(palette_tokens, "bg_surface", "#F7F7F7")
        )
        self.configure(bg=bg_surface)
        self.redraw()

    def redraw(self) -> None:
        """Redraw all stage pills and connecting chevrons based on canvas width.

        Parameters
        ------------
        None

        Returns
        --------
            None: None object
                Clears and renders stage pills.
        """
        self.delete("all")
        self.pill_regions.clear()

        palette = (
            self.theme_manager.get_palette() if self.theme_manager is not None else None
        )

        def token(name: str, default: str) -> str:
            return getattr(palette, name) if palette is not None else default

        accent_color = token("accent_primary", "#2A62A6")
        accent_hover = token("accent_hover", "#1F4F8A")
        border_color = token("border_color", "#BDBDBD")
        bg_input = token("bg_input", "#FFFFFF")
        fg_secondary = token("fg_secondary", "#555555")
        fg_disabled = token("fg_disabled", "#9A9A9A")
        status_success = token("status_success", "#2E7D32")

        total_width = float(self.winfo_width())
        total_height = float(self.winfo_height())
        if total_width < 100:
            total_width = 700.0
        if total_height < 20:
            total_height = float(self.cget("height"))

        stage_count = len(self.stages)
        if stage_count == 0:
            return

        arrow_space = 28.0
        margin_x = 1.0
        usable_width = (
            total_width - (2.0 * margin_x) - ((stage_count - 1) * arrow_space)
        )
        box_width = max(80.0, usable_width / stage_count)
        start_y = 1.0
        end_y = total_height - 2.0
        center_y = (start_y + end_y) / 2.0

        for idx, stage in enumerate(self.stages):
            start_x = margin_x + idx * (box_width + arrow_space)
            end_x = start_x + box_width
            self.pill_regions.append((start_x, start_y, end_x, end_y, stage))

            # Stages that will run share the accent colour; skipped stages
            # are drawn as an empty outlined box.
            if stage.state in ("enabled", "locked"):
                fill_color, outline_color = accent_color, accent_hover
                title_color, subtitle_color = "#FFFFFF", "#DCE7F5"
            elif stage.state == "running":
                fill_color, outline_color = accent_hover, accent_hover
                title_color, subtitle_color = "#FFFFFF", "#DCE7F5"
            elif stage.state == "done":
                fill_color, outline_color = status_success, status_success
                title_color, subtitle_color = "#FFFFFF", "#E3F1E4"
            else:  # skipped
                fill_color, outline_color = bg_input, border_color
                title_color, subtitle_color = fg_disabled, fg_disabled

            self.create_rectangle(
                start_x,
                start_y,
                end_x,
                end_y,
                fill=fill_color,
                outline=outline_color,
                width=1,
            )

            title_text = stage.title
            if stage.state == "skipped":
                title_text = f"{stage.title} (skipped)"
            center_x = (start_x + end_x) / 2.0
            self.create_text(
                center_x,
                center_y - 8,
                text=title_text,
                fill=title_color,
                font="NFACTBodyBold",
            )
            self.create_text(
                center_x,
                center_y + 9,
                text=stage.subtitle,
                fill=subtitle_color,
                font="NFACTMonoSmall",
            )

            # Arrow connector to the next stage
            if idx < stage_count - 1:
                arrow_left = end_x + 6.0
                arrow_right = end_x + arrow_space - 6.0
                self.create_line(
                    arrow_left,
                    center_y,
                    arrow_right,
                    center_y,
                    fill=fg_secondary,
                    width=1,
                    arrow="last",
                    arrowshape=(8, 9, 4),
                )
