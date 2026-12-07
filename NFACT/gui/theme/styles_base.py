"""
Base ttk style configuration for frames, labels, buttons, and separators.

The look deliberately mirrors the FSL desktop tools (FSLeyes and the FSL Tk
GUIs): flat neutral surfaces, 1-px borders, compact padding, a single blue
accent reserved for the primary action and the current selection.
"""

from tkinter import ttk

from NFACT.gui.theme.palette import Palette


def _configure_button(
    style_engine: ttk.Style,
    style_name: str,
    background: str,
    foreground: str,
    border: str,
    hover: str,
    pressed: str,
    palette: Palette,
    padding: tuple = (10, 3),
    font: str = "NFACTBody",
    disabled_bg: str = "",
) -> None:
    """Configure a flat clam button style with a 1-px border.

    Parameters
    ------------
    style_engine: ttk.Style
        Tkinter ttk style manager.
    style_name: str
        Name of the ttk style to configure.
    background: str
        Resting fill colour.
    foreground: str
        Text colour.
    border: str
        Border colour.
    hover: str
        Fill colour while hovered.
    pressed: str
        Fill colour while pressed.
    palette: Palette
        Current color palette tokens.
    padding: tuple
        Inner padding. Defaults to (10, 3).
    font: str
        Named font. Defaults to "NFACTBody".
    disabled_bg: str
        Fill colour while disabled. Defaults to palette.bg_surface_alt.

    Returns
    --------
        None: None object
            Applies style in-place.
    """
    disabled_fill = disabled_bg or palette.bg_surface_alt
    style_engine.configure(
        style_name,
        background=background,
        foreground=foreground,
        bordercolor=border,
        lightcolor=background,
        darkcolor=background,
        focuscolor=foreground,
        relief="flat",
        borderwidth=1,
        padding=padding,
        font=font,
        anchor="center",
    )
    style_engine.map(
        style_name,
        background=[
            ("disabled", disabled_fill),
            ("pressed", pressed),
            ("active", hover),
        ],
        lightcolor=[
            ("disabled", disabled_fill),
            ("pressed", pressed),
            ("active", hover),
        ],
        darkcolor=[
            ("disabled", disabled_fill),
            ("pressed", pressed),
            ("active", hover),
        ],
        bordercolor=[("disabled", palette.border_color), ("focus", border)],
        foreground=[("disabled", palette.fg_disabled)],
    )


def configure_base_styles(style_engine: ttk.Style, palette: Palette) -> None:
    """Configure foundational frame, label, button, and separator styles.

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
    # Root defaults inherited by every ttk widget
    style_engine.configure(
        ".",
        background=palette.bg_primary,
        foreground=palette.fg_primary,
        bordercolor=palette.border_color,
        lightcolor=palette.bg_primary,
        darkcolor=palette.bg_primary,
        troughcolor=palette.bg_surface_alt,
        selectbackground=palette.accent_primary,
        selectforeground="#FFFFFF",
        focuscolor=palette.border_focus,
        font="NFACTBody",
    )

    # Frames
    style_engine.configure("TFrame", background=palette.bg_primary)
    style_engine.configure("Surface.TFrame", background=palette.bg_surface)
    style_engine.configure("SurfaceAlt.TFrame", background=palette.bg_surface_alt)
    style_engine.configure("Card.TFrame", background=palette.bg_surface)
    style_engine.configure("CardHeader.TFrame", background=palette.bg_surface_alt)
    style_engine.configure("Header.TFrame", background=palette.bg_surface)
    style_engine.configure("Sidebar.TFrame", background=palette.bg_surface_alt)
    style_engine.configure("Console.TFrame", background=palette.bg_console)
    style_engine.configure("StatusBar.TFrame", background=palette.bg_surface_alt)

    # Separators
    style_engine.configure("TSeparator", background=palette.border_color)

    # General labels
    label_specs = {
        "TLabel": (palette.bg_primary, palette.fg_primary, "NFACTBody"),
        "Surface.TLabel": (palette.bg_surface, palette.fg_primary, "NFACTBody"),
        "SurfaceAlt.TLabel": (
            palette.bg_surface_alt,
            palette.fg_primary,
            "NFACTBody",
        ),
        "Muted.TLabel": (palette.bg_primary, palette.fg_secondary, "NFACTCaption"),
        "Muted.Surface.TLabel": (
            palette.bg_surface,
            palette.fg_secondary,
            "NFACTCaption",
        ),
        # Application header
        "Header.TLabel": (palette.bg_surface, palette.fg_secondary, "NFACTBody"),
        "HeaderTitle.TLabel": (
            palette.bg_surface,
            palette.fg_primary,
            "NFACTTitle",
        ),
        "HeaderSubtitle.TLabel": (
            palette.bg_surface,
            palette.fg_secondary,
            "NFACTBody",
        ),
        # Module page header
        "PageTitle.TLabel": (palette.bg_primary, palette.fg_primary, "NFACTTitle"),
        "PageSubtitle.TLabel": (
            palette.bg_primary,
            palette.fg_secondary,
            "NFACTBody",
        ),
        # Cards
        "CardTitle.TLabel": (
            palette.bg_surface_alt,
            palette.fg_primary,
            "NFACTBodyBold",
        ),
        "CardSubtitle.TLabel": (
            palette.bg_surface_alt,
            palette.fg_secondary,
            "NFACTCaption",
        ),
        "BannerTitle.TLabel": (
            palette.bg_surface,
            palette.fg_primary,
            "NFACTBodyBold",
        ),
        "CardChevron.TLabel": (
            palette.bg_surface_alt,
            palette.fg_secondary,
            "NFACTBody",
        ),
        "FlagBadge.TLabel": (
            palette.bg_surface,
            palette.fg_secondary,
            "NFACTMonoSmall",
        ),
        "Required.TLabel": (palette.bg_surface, palette.fg_primary, "NFACTBodyBold"),
        # Navigation sidebar
        "NavItem.TLabel": (palette.bg_surface_alt, palette.fg_primary, "NFACTBody"),
        "NavItemActive.TLabel": (palette.accent_primary, "#FFFFFF", "NFACTBodyBold"),
        "NavCli.TLabel": (
            palette.bg_surface_alt,
            palette.fg_secondary,
            "NFACTMonoSmall",
        ),
        "NavCliActive.TLabel": (palette.accent_primary, "#DCE7F5", "NFACTMonoSmall"),
        "NavSection.TLabel": (
            palette.bg_surface_alt,
            palette.fg_secondary,
            "NFACTCaption",
        ),
        # Status bar
        "StatusIdle.TLabel": (
            palette.bg_surface_alt,
            palette.fg_secondary,
            "NFACTCaption",
        ),
        "StatusRunning.TLabel": (
            palette.bg_surface_alt,
            palette.status_running,
            "NFACTCaption",
        ),
        "StatusSuccess.TLabel": (
            palette.bg_surface_alt,
            palette.status_success,
            "NFACTCaption",
        ),
        "StatusError.TLabel": (
            palette.bg_surface_alt,
            palette.status_error,
            "NFACTCaption",
        ),
        "StatusInfo.TLabel": (
            palette.bg_surface_alt,
            palette.fg_secondary,
            "NFACTMonoSmall",
        ),
        "ErrorText.Surface.TLabel": (
            palette.bg_surface,
            palette.status_error,
            "NFACTCaption",
        ),
    }
    for style_name, (background, foreground, font_name) in label_specs.items():
        style_engine.configure(
            style_name,
            background=background,
            foreground=foreground,
            font=font_name,
        )

    # Buttons
    _configure_button(
        style_engine,
        "TButton",
        background=palette.button_bg,
        foreground=palette.button_fg,
        border=palette.border_color,
        hover=palette.button_hover,
        pressed=palette.border_color,
        palette=palette,
    )
    _configure_button(
        style_engine,
        "Accent.TButton",
        background=palette.accent_primary,
        foreground="#FFFFFF",
        border=palette.accent_hover,
        hover=palette.accent_hover,
        pressed=palette.accent_hover,
        palette=palette,
        padding=(14, 3),
        font="NFACTBodyBold",
    )
    _configure_button(
        style_engine,
        "Danger.TButton",
        background=palette.danger_bg,
        foreground=palette.danger_fg,
        border=palette.danger_hover,
        hover=palette.danger_hover,
        pressed=palette.danger_hover,
        palette=palette,
        padding=(14, 3),
    )
    _configure_button(
        style_engine,
        "Ghost.TButton",
        background=palette.bg_surface,
        foreground=palette.fg_primary,
        border=palette.bg_surface,
        hover=palette.button_hover,
        pressed=palette.border_color,
        palette=palette,
        padding=(6, 3),
        disabled_bg=palette.bg_surface,
    )
    style_engine.map(
        "Ghost.TButton",
        bordercolor=[
            ("active", palette.border_color),
            ("disabled", palette.bg_surface),
        ],
    )
    _configure_button(
        style_engine,
        "Icon.TButton",
        background=palette.button_bg,
        foreground=palette.button_fg,
        border=palette.border_color,
        hover=palette.button_hover,
        pressed=palette.border_color,
        palette=palette,
        padding=(4, 2),
    )
    _configure_button(
        style_engine,
        "Header.TButton",
        background=palette.button_bg,
        foreground=palette.button_fg,
        border=palette.border_color,
        hover=palette.button_hover,
        pressed=palette.border_color,
        palette=palette,
        padding=(8, 2),
    )
