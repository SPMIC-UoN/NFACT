"""
Style configuration for containers, notebooks, treeviews, and progress bars.
"""

from tkinter import ttk

from NFACT.gui.theme.palette import Palette


def configure_container_styles(style_engine: ttk.Style, palette: Palette) -> None:
    """Configure notebook, treeview, paned window, and progress bar styles.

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
    # PanedWindow & sash
    style_engine.configure("TPanedwindow", background=palette.bg_primary)
    style_engine.configure(
        "Sash",
        background=palette.bg_primary,
        bordercolor=palette.bg_primary,
        lightcolor=palette.bg_primary,
        darkcolor=palette.bg_primary,
        sashthickness=6,
        gripcount=0,
    )

    # Standard notebook (log console drawer): conventional desktop tabs
    style_engine.configure(
        "TNotebook",
        background=palette.bg_primary,
        bordercolor=palette.border_color,
        lightcolor=palette.bg_surface,
        darkcolor=palette.bg_surface,
        tabmargins=[0, 2, 0, 0],
    )
    style_engine.configure(
        "TNotebook.Tab",
        background=palette.bg_surface_alt,
        foreground=palette.fg_secondary,
        bordercolor=palette.border_color,
        lightcolor=palette.bg_surface_alt,
        darkcolor=palette.bg_surface_alt,
        padding=[12, 3],
        font="NFACTBody",
    )
    style_engine.map(
        "TNotebook.Tab",
        background=[
            ("selected", palette.bg_surface),
            ("active", palette.button_hover),
        ],
        lightcolor=[("selected", palette.bg_surface)],
        darkcolor=[("selected", palette.bg_surface)],
        foreground=[
            ("selected", palette.fg_primary),
            ("active", palette.fg_primary),
        ],
        expand=[("selected", [0, 2, 0, 0])],
    )

    # Hidden notebook (sidebar page switching without visible tabs)
    style_engine.configure(
        "Hidden.TNotebook",
        background=palette.bg_primary,
        borderwidth=0,
        highlightthickness=0,
        tabmargins=0,
    )
    try:
        style_engine.layout("Hidden.TNotebook.Tab", [])
        style_engine.layout(
            "Hidden.TNotebook", [("Notebook.client", {"sticky": "nswe"})]
        )
    except Exception:
        pass

    # Treeview
    style_engine.configure(
        "Treeview",
        background=palette.bg_input,
        foreground=palette.fg_primary,
        fieldbackground=palette.bg_input,
        bordercolor=palette.border_color,
        lightcolor=palette.bg_input,
        darkcolor=palette.bg_input,
        rowheight=22,
        font="NFACTMonoSmall",
    )
    style_engine.map(
        "Treeview",
        background=[("selected", palette.accent_primary)],
        foreground=[("selected", "#FFFFFF")],
    )
    style_engine.configure(
        "Treeview.Heading",
        background=palette.bg_surface_alt,
        foreground=palette.fg_primary,
        bordercolor=palette.border_color,
        lightcolor=palette.bg_surface_alt,
        darkcolor=palette.bg_surface_alt,
        relief="flat",
        font="NFACTBodyBold",
        padding=(6, 3),
    )
    style_engine.map(
        "Treeview.Heading", background=[("active", palette.button_hover)]
    )

    # Progressbar
    style_engine.configure(
        "Horizontal.TProgressbar",
        background=palette.accent_primary,
        troughcolor=palette.bg_input,
        bordercolor=palette.border_color,
        lightcolor=palette.accent_primary,
        darkcolor=palette.accent_primary,
        thickness=8,
    )
