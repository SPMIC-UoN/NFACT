"""
Color palette definitions, spacing tokens, and typography sizing.
"""

from dataclasses import asdict, dataclass, fields
from typing import Any, Iterator


@dataclass(frozen=True)
class Palette:
    """Color palette token set for NFACT GUI themes.

    Usage
    -----
    palette = dark_palette()
    bg_color = palette.bg_primary
    """

    bg_primary: str
    bg_surface: str
    bg_surface_alt: str
    bg_input: str
    bg_console: str
    fg_primary: str
    fg_secondary: str
    fg_disabled: str
    accent_primary: str
    accent_hover: str
    accent_secondary: str
    accent_tertiary: str
    border_color: str
    border_focus: str
    status_success: str
    status_running: str
    status_warning: str
    status_error: str
    button_bg: str
    button_fg: str
    button_hover: str
    danger_bg: str
    danger_fg: str
    danger_hover: str
    ansi: dict[str, str]

    def __getitem__(self, item_key: str) -> Any:
        """Allow dictionary-style access to palette attributes.

        Parameters
        ------------
        item_key: str
            Name of the color attribute.

        Returns
        --------
            Any: attribute value
                The color string or sub-dictionary.
        """
        if not hasattr(self, str(item_key)):
            raise KeyError(item_key)
        return getattr(self, str(item_key))

    def __contains__(self, item_key: object) -> bool:
        """Check if an attribute name exists on the palette.

        Parameters
        ------------
        item_key: object
            Name of color attribute to check.

        Returns
        --------
            bool: boolean flag
                True if attribute exists, False otherwise.
        """
        return hasattr(self, str(item_key))

    def __iter__(self) -> Iterator[str]:
        """Iterate over field names of the palette.

        Parameters
        ------------
        None

        Returns
        --------
            Iterator[str]: field name iterator
                Iterator yielding token attribute names.
        """
        for field_def in fields(self):
            yield field_def.name

    def get(self, item_key: str, default_val: Any = None) -> Any:
        """Get attribute with a fallback default.

        Parameters
        ------------
        item_key: str
            Name of the color attribute.
        default_val: Any
            Default value if key is not found. Defaults to None.

        Returns
        --------
            Any: attribute value
                The color string or default value.
        """
        return getattr(self, item_key, default_val)

    def to_dict(self) -> dict[str, Any]:
        """Convert the palette dataclass into a regular dictionary.

        Parameters
        ------------
        None

        Returns
        --------
            dict: dictionary object
                Dictionary containing all palette key-value pairs.
        """
        return asdict(self)


@dataclass(frozen=True)
class Spacing:
    """Spacing scale (pixels) used for every padx/pady in the GUI.

    Usage
    -----
    spacing = Spacing()
    frame.grid(padx=spacing.medium)
    """

    xs: int = 4
    small: int = 8
    medium: int = 12
    large: int = 16
    xlarge: int = 24


@dataclass(frozen=True)
class FontSizes:
    """Typography scale (points) for named fonts in the NFACT GUI.

    Sizes follow the compact desktop scale used by FSLeyes and the FSL
    Tk GUIs (10 pt body text), rather than a web-style scale.

    Usage
    -----
    sizes = FontSizes()
    title_pt = sizes.title
    """

    title: int = 13
    section: int = 11
    body: int = 10
    body_bold: int = 10
    caption: int = 9
    mono: int = 10
    mono_small: int = 9


# Console colours are shared by both themes because the console is always
# rendered on a dark, terminal-style background.
_CONSOLE_ANSI = {
    "ansi_pink": "#8FB8E6",
    "ansi_deep_pink": "#6FA3DC",
    "ansi_purple": "#A9C7EC",
    "ansi_darker_pink": "#5A93D2",
    "ansi_plum": "#C9DCF2",
    "ansi_amethyst": "#9DBDE3",
    "ansi_lav": "#D5E3F3",
    "ansi_light_pink": "#E3ECF7",
    "ansi_yellow": "#E5C07B",
    "ansi_cyan": "#56B6C2",
    "ansi_red": "#E06C75",
    "ansi_green": "#98C379",
}


def dark_palette() -> Palette:
    """Construct the dark theme palette tokens.

    Neutral charcoal greys with an FSL-blue accent, in the spirit of
    FSLeyes running under a dark desktop theme.

    Parameters
    ------------
    None

    Returns
    --------
        Palette: palette object
            Configured dark theme Palette instance.
    """
    return Palette(
        bg_primary="#2B2B2B",
        bg_surface="#323232",
        bg_surface_alt="#3B3B3B",
        bg_input="#242424",
        bg_console="#1B1B1B",
        fg_primary="#E8E8E8",
        fg_secondary="#ABABAB",
        fg_disabled="#767676",
        accent_primary="#3A78C2",
        accent_hover="#2F67AA",
        accent_secondary="#9CC1EA",
        accent_tertiary="#9CC1EA",
        border_color="#4F4F4F",
        border_focus="#5B93D6",
        status_success="#7BC47F",
        status_running="#9CC1EA",
        status_warning="#E5B567",
        status_error="#EF6F6C",
        button_bg="#434343",
        button_fg="#E8E8E8",
        button_hover="#4E4E4E",
        danger_bg="#B3261E",
        danger_fg="#FFFFFF",
        danger_hover="#93201A",
        ansi=dict(_CONSOLE_ANSI),
    )


def light_palette() -> Palette:
    """Construct the light (default) theme palette tokens.

    Neutral light greys matching the native GTK look of FSLeyes and the
    FSL Tk GUIs (Feat, Melodic, BET), with an FSL-blue accent.

    Parameters
    ------------
    None

    Returns
    --------
        Palette: palette object
            Configured light theme Palette instance.
    """
    return Palette(
        bg_primary="#ECECEC",
        bg_surface="#F7F7F7",
        bg_surface_alt="#E3E3E3",
        bg_input="#FFFFFF",
        bg_console="#1E1E1E",
        fg_primary="#1C1C1C",
        fg_secondary="#555555",
        fg_disabled="#9A9A9A",
        accent_primary="#2A62A6",
        accent_hover="#1F4F8A",
        accent_secondary="#1F4F8A",
        accent_tertiary="#2A62A6",
        border_color="#BDBDBD",
        border_focus="#2A62A6",
        status_success="#2E7D32",
        status_running="#2A62A6",
        status_warning="#9A6700",
        status_error="#C62828",
        button_bg="#E4E4E4",
        button_fg="#1C1C1C",
        button_hover="#D6D6D6",
        danger_bg="#C62828",
        danger_fg="#FFFFFF",
        danger_hover="#A31F1F",
        ansi=dict(_CONSOLE_ANSI),
    )


DARK_THEME = dark_palette()
LIGHT_THEME = light_palette()
