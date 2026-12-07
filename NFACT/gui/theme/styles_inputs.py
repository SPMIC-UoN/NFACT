"""
Style configuration for inputs, choice widgets, spinboxes, and scrollbars.
"""

from tkinter import ttk

from NFACT.gui.theme.palette import Palette


def _configure_field(
    style_engine: ttk.Style,
    style_name: str,
    palette: Palette,
    border: str,
    focus_border: str,
    extra_options: dict,
) -> None:
    """Configure a 1-px bordered text field style (entry / spinbox / combobox).

    Parameters
    ------------
    style_engine: ttk.Style
        Tkinter ttk style manager.
    style_name: str
        Name of the ttk style to configure.
    palette: Palette
        Current color palette tokens.
    border: str
        Resting border colour.
    focus_border: str
        Border colour while focused.
    extra_options: dict
        Additional style options to apply.

    Returns
    --------
        None: None object
            Applies style in-place.
    """
    style_engine.configure(
        style_name,
        fieldbackground=palette.bg_input,
        foreground=palette.fg_primary,
        insertcolor=palette.fg_primary,
        bordercolor=border,
        lightcolor=palette.bg_input,
        darkcolor=palette.bg_input,
        selectbackground=palette.accent_primary,
        selectforeground="#FFFFFF",
        padding=(4, 2),
        font="NFACTBody",
        **extra_options,
    )
    style_engine.map(
        style_name,
        bordercolor=[("focus", focus_border), ("disabled", palette.border_color)],
        lightcolor=[("focus", focus_border)],
        darkcolor=[("focus", focus_border)],
        fieldbackground=[("disabled", palette.bg_surface_alt)],
        foreground=[("disabled", palette.fg_disabled)],
    )


def _configure_indicator(
    style_engine: ttk.Style,
    style_name: str,
    palette: Palette,
    background: str,
) -> None:
    """Configure a check/radio button style with clam indicator options.

    Parameters
    ------------
    style_engine: ttk.Style
        Tkinter ttk style manager.
    style_name: str
        Name of the ttk style to configure.
    palette: Palette
        Current color palette tokens.
    background: str
        Background colour of the parent surface.

    Returns
    --------
        None: None object
            Applies style in-place.
    """
    style_engine.configure(
        style_name,
        background=background,
        foreground=palette.fg_primary,
        font="NFACTBody",
        indicatorbackground=palette.bg_input,
        indicatorforeground=palette.accent_primary,
        upperbordercolor=palette.border_color,
        lowerbordercolor=palette.border_color,
        indicatormargin=(0, 0, 6, 0),
        focuscolor=background,
        padding=(0, 2),
    )
    style_engine.map(
        style_name,
        background=[("active", background)],
        indicatorbackground=[
            ("disabled", palette.bg_surface_alt),
            ("pressed", palette.bg_surface_alt),
        ],
        upperbordercolor=[("focus", palette.border_focus)],
        lowerbordercolor=[("focus", palette.border_focus)],
        foreground=[("disabled", palette.fg_disabled)],
    )


def configure_input_styles(style_engine: ttk.Style, palette: Palette) -> None:
    """Configure input fields, spinboxes, selectors, and scrollbars.

    Parameters
    ------------
    style_engine: ttk.Style
        Tkinter ttk style manager.
    palette: Palette
        Current color palette tokens.

    Returns
    --------
        None: None object
            Applies styles in-place.
    """
    # Entries
    _configure_field(
        style_engine, "TEntry", palette, palette.border_color, palette.border_focus, {}
    )
    _configure_field(
        style_engine,
        "Invalid.TEntry",
        palette,
        palette.status_error,
        palette.status_error,
        {},
    )

    # Comboboxes
    _configure_field(
        style_engine,
        "TCombobox",
        palette,
        palette.border_color,
        palette.border_focus,
        {"background": palette.button_bg, "arrowcolor": palette.fg_secondary},
    )
    style_engine.map(
        "TCombobox",
        fieldbackground=[
            ("readonly", palette.bg_input),
            ("disabled", palette.bg_surface_alt),
        ],
        selectbackground=[("readonly", palette.bg_input)],
        selectforeground=[("readonly", palette.fg_primary)],
        background=[("active", palette.button_hover)],
    )

    # Spinboxes
    spin_extra = {"background": palette.button_bg, "arrowcolor": palette.fg_secondary}
    _configure_field(
        style_engine,
        "TSpinbox",
        palette,
        palette.border_color,
        palette.border_focus,
        spin_extra,
    )
    _configure_field(
        style_engine,
        "Invalid.TSpinbox",
        palette,
        palette.status_error,
        palette.status_error,
        spin_extra,
    )

    # Check and radio buttons
    _configure_indicator(style_engine, "TCheckbutton", palette, palette.bg_primary)
    _configure_indicator(
        style_engine, "Surface.TCheckbutton", palette, palette.bg_surface
    )
    _configure_indicator(style_engine, "TRadiobutton", palette, palette.bg_primary)
    _configure_indicator(
        style_engine, "Surface.TRadiobutton", palette, palette.bg_surface
    )

    # Segmented radio buttons: rendered as a joined button group (no indicator)
    style_engine.layout(
        "Segment.TRadiobutton",
        [
            (
                "Button.border",
                {
                    "sticky": "nswe",
                    "border": "1",
                    "children": [
                        (
                            "Button.padding",
                            {
                                "sticky": "nswe",
                                "children": [
                                    ("Radiobutton.label", {"sticky": "nswe"})
                                ],
                            },
                        )
                    ],
                },
            )
        ],
    )
    style_engine.configure(
        "Segment.TRadiobutton",
        background=palette.button_bg,
        foreground=palette.button_fg,
        bordercolor=palette.border_color,
        lightcolor=palette.button_bg,
        darkcolor=palette.button_bg,
        relief="flat",
        font="NFACTBody",
        padding=(12, 3),
        anchor="center",
    )
    style_engine.map(
        "Segment.TRadiobutton",
        background=[
            ("selected", palette.accent_primary),
            ("active", palette.button_hover),
        ],
        lightcolor=[
            ("selected", palette.accent_primary),
            ("active", palette.button_hover),
        ],
        darkcolor=[
            ("selected", palette.accent_primary),
            ("active", palette.button_hover),
        ],
        bordercolor=[("selected", palette.accent_hover)],
        foreground=[
            ("selected", "#FFFFFF"),
            ("disabled", palette.fg_disabled),
        ],
    )

    # Labelframe
    style_engine.configure(
        "TLabelframe",
        background=palette.bg_surface,
        bordercolor=palette.border_color,
        darkcolor=palette.bg_surface,
        lightcolor=palette.bg_surface,
        relief="solid",
        borderwidth=1,
    )
    style_engine.configure(
        "TLabelframe.Label",
        background=palette.bg_surface,
        foreground=palette.fg_primary,
        font="NFACTBodyBold",
    )

    # Scrollbars: slim, flat, no arrows
    for orientation in ("Vertical", "Horizontal"):
        scroll_style = f"{orientation}.TScrollbar"
        style_engine.configure(
            scroll_style,
            background=palette.button_hover,
            bordercolor=palette.bg_primary,
            lightcolor=palette.button_hover,
            darkcolor=palette.button_hover,
            arrowcolor=palette.fg_secondary,
            troughcolor=palette.bg_primary,
            relief="flat",
            arrowsize=11,
            gripcount=0,
            width=11,
        )
        thumb_states = [
            ("pressed", palette.fg_disabled),
            ("active", palette.border_color),
        ]
        style_engine.map(
            scroll_style,
            background=thumb_states,
            lightcolor=thumb_states,
            darkcolor=thumb_states,
        )
