from app.graph import NODE_NAMES, build_graph, route_after_decision, route_after_selector
from app.state import Topic, TopicStatus, new_state


def base_state():
    state = new_state("s1", "Build X", "docs/designs/x.md")
    state["topics"] = [Topic(id="a", title="A", why_it_matters="w")]
    return state


def test_route_after_selector_goes_to_researcher_while_topics_are_open():
    assert route_after_selector(base_state()) == "researcher"


def test_route_after_selector_finalizes_when_nothing_is_open():
    state = base_state()
    state["topics"][0].status = TopicStatus.RESOLVED
    assert route_after_selector(state) == "finalize"


def test_route_after_selector_finalizes_when_the_user_ended_early():
    state = base_state()
    state["finalized"] = True
    assert route_after_selector(state) == "finalize"


def test_route_after_decision_challenges_on_divergence():
    state = base_state()
    state["current_recommendation"] = "Postgres"
    state["transcript"] = []
    state["current_options"] = []
    state["challenge_issued"] = False
    state["user_choice"] = "SQLite"
    assert route_after_decision(state) == "challenger"


def test_route_after_decision_skips_the_challenger_on_agreement():
    state = base_state()
    state["current_recommendation"] = "Postgres"
    state["user_choice"] = "Postgres"
    state["challenge_issued"] = False
    assert route_after_decision(state) == "recorder"


def test_route_after_decision_challenges_at_most_once_per_topic():
    state = base_state()
    state["current_recommendation"] = "Postgres"
    state["user_choice"] = "SQLite"
    state["challenge_issued"] = True
    assert route_after_decision(state) == "recorder"


def test_agreement_path_visits_every_node_except_the_challenger():
    visited: list[str] = []

    def stub(name, updates=None):
        def node(state, config):
            visited.append(name)
            return dict(updates or {})

        return node

    nodes = {
        "agenda_builder": stub("agenda_builder", {"topics": [Topic(id="a", title="A", why_it_matters="w")]}),
        "agenda_review": stub("agenda_review"),
        "topic_selector": stub("topic_selector", {"current_topic_id": "a"}),
        "researcher": stub("researcher"),
        "advisor": stub("advisor", {"current_recommendation": "Postgres"}),
        "decision_gate": stub("decision_gate", {"user_choice": "Postgres"}),
        "challenger": stub("challenger"),
        "challenge_gate": stub("challenge_gate"),
        "recorder": stub(
            "recorder",
            {"topics": [Topic(id="a", title="A", why_it_matters="w", status=TopicStatus.RESOLVED)]},
        ),
        "doc_writer": stub("doc_writer"),
        "finalize": stub("finalize", {"finalized": True}),
    }
    graph = build_graph(nodes)
    graph.invoke(new_state("s1", "Build X", "docs/designs/x.md"), {"configurable": {"thread_id": "t1"}})

    assert "challenger" not in visited
    assert visited[:3] == ["agenda_builder", "agenda_review", "topic_selector"]
    assert "recorder" in visited and "doc_writer" in visited and "finalize" in visited


def test_divergence_path_visits_the_challenger_once():
    visited: list[str] = []

    def stub(name, updates=None):
        def node(state, config):
            visited.append(name)
            return dict(updates or {})

        return node

    nodes = {
        "agenda_builder": stub("agenda_builder", {"topics": [Topic(id="a", title="A", why_it_matters="w")]}),
        "agenda_review": stub("agenda_review"),
        "topic_selector": stub("topic_selector", {"current_topic_id": "a"}),
        "researcher": stub("researcher"),
        "advisor": stub("advisor", {"current_recommendation": "Postgres"}),
        "decision_gate": stub("decision_gate", {"user_choice": "SQLite"}),
        "challenger": stub("challenger", {"challenge_issued": True}),
        "challenge_gate": stub("challenge_gate"),
        "recorder": stub(
            "recorder",
            {"topics": [Topic(id="a", title="A", why_it_matters="w", status=TopicStatus.RESOLVED)]},
        ),
        "doc_writer": stub("doc_writer"),
        "finalize": stub("finalize", {"finalized": True}),
    }
    graph = build_graph(nodes)
    graph.invoke(new_state("s1", "Build X", "docs/designs/x.md"), {"configurable": {"thread_id": "t1"}})

    assert visited.count("challenger") == 1
    assert "challenge_gate" in visited


def test_node_names_are_the_full_set_the_builder_expects():
    assert set(NODE_NAMES) == {
        "agenda_builder", "agenda_review", "topic_selector", "researcher",
        "advisor", "decision_gate", "challenger", "challenge_gate",
        "recorder", "doc_writer", "finalize",
    }


def test_build_graph_rejects_a_missing_node_loudly():
    import pytest

    with pytest.raises(ValueError, match="missing node"):
        build_graph({"agenda_builder": lambda s, c: {}})
