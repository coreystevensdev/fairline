from fairline.agents.pick import TOOLS_BY_NAME, offered_tools


def test_every_tool_is_offered_with_history_and_scenarios():
    state = {"sim_scenarios": {"game-1": {"as_reported": {"h2h": 0.6}}}}
    assert offered_tools(state, True) == ["price_check", "line_history", "simulate", "submit_picks"]


def test_line_history_is_left_off_without_snapshots():
    assert "line_history" not in offered_tools({"sim_scenarios": {"game-1": {}}}, False)


def test_simulate_is_left_off_without_scenarios():
    assert "simulate" not in offered_tools({"sim_scenarios": {}}, True)
    assert offered_tools({}, False) == ["price_check", "submit_picks"]


def _objects(schema: dict):
    if schema.get("type") == "object":
        yield schema
    for child in schema.get("properties", {}).values():
        yield from _objects(child)
    if "items" in schema:
        yield from _objects(schema["items"])


def test_every_tool_is_strict_and_closed():
    for tool in TOOLS_BY_NAME.values():
        assert tool["strict"] is True
        for obj in _objects(tool["input_schema"]):
            assert obj["additionalProperties"] is False
            assert set(obj["required"]) == set(obj["properties"])
