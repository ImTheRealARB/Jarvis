"""Reading a window's tree (tools/uia.py). The tree is faked: no window is read."""

from types import SimpleNamespace

from jarvis.tools import uia

FAKE_IDS = SimpleNamespace(UIA_NamePropertyId=1, UIA_ControlTypePropertyId=2, UIA_BoundingRectanglePropertyId=3,
                           UIA_IsOffscreenPropertyId=4, UIA_IsTogglePatternAvailablePropertyId=5,
                           UIA_ToggleToggleStatePropertyId=6, TreeScope_Subtree=7)


class Element:
    CachedControlType = 50000
    CachedBoundingRectangle = SimpleNamespace(left=1, top=2, right=3, bottom=4)

    def __init__(self, name, *children):
        self.CachedName, self.children = name, children

    toggle = None  # 0 = off, 1 = on, None = not a switch

    def GetCachedPropertyValue(self, prop):
        return self.toggle is not None if prop == FAKE_IDS.UIA_IsTogglePatternAvailablePropertyId else self.toggle

    def GetCachedChildren(self):
        if not self.children:
            return None  # what UI Automation gives for a leaf
        return SimpleNamespace(Length=len(self.children), GetElement=self.children.__getitem__)


class Automation:
    ControlViewCondition = "controls"

    def __init__(self):
        self.request = SimpleNamespace(AddProperty=lambda prop: None)

    def CreateCacheRequest(self):
        return self.request

    def CreatePropertyCondition(self, prop, value):
        return (prop, value)

    def CreateAndCondition(self, a, b):
        return (a, b)


def read(monkeypatch, top):
    automation = Automation()
    monkeypatch.setattr(uia, "_automation", automation)
    root = SimpleNamespace(BuildUpdatedCache=lambda request: top)
    return uia._on_screen_elements(root, FAKE_IDS), automation.request


def test_elements_come_in_tree_order_without_the_window_itself(monkeypatch):
    top = Element("window", Element("a", Element("a1"), Element("a2")), Element("b"))
    raw, request = read(monkeypatch, top)
    assert [r[0] for r in raw] == ["a", "a1", "a2", "b"]
    assert raw[0][2] == (1, 2, 3, 4)
    assert request.TreeScope == FAKE_IDS.TreeScope_Subtree
    assert request.TreeFilter == ("controls", (FAKE_IDS.UIA_IsOffscreenPropertyId, False))


def test_a_switch_brings_its_state_along(monkeypatch):
    off, plain = Element("CCleaner"), Element("Back")
    off.toggle = 0
    assert [r[4] for r in read(monkeypatch, Element("window", off, plain))[0]] == ["off", ""]


def test_an_empty_window_gives_an_empty_list(monkeypatch):
    assert read(monkeypatch, Element("window"))[0] == []


def test_a_very_deep_page_does_not_hit_pythons_recursion_limit(monkeypatch):
    deep = Element("leaf")
    for _ in range(5000):
        deep = Element("level", deep)
    assert len(read(monkeypatch, deep)[0]) == 5000
