from fairline.figures import untraced_figures


def test_a_figure_a_source_carries_is_traced():
    assert untraced_figures("edge +2.4%", ["edge +2.4%"]) == []


def test_a_rounded_figure_traces_at_its_own_precision():
    assert untraced_figures("about 2% edge", ["edge +2.38%"]) == []
    assert untraced_figures("2.4%", ["2.38%"]) == []
    assert untraced_figures("2.3%", ["2.38%"]) == ["2.3%"]


def test_a_figure_no_source_carries_is_named():
    assert untraced_figures("edge 3.1%", ["edge +2.4%"]) == ["3.1%"]


def test_a_percentage_ignores_its_sign_and_a_price_keeps_it():
    assert untraced_figures("2.4% below the floor", ["edge -2.4%"]) == []
    assert untraced_figures("Bills at -140", ["fanduel +140"]) == ["-140"]


def test_a_price_has_to_match_exactly():
    assert untraced_figures("+145", ["+140"]) == ["+145"]


def test_a_decimal_probability_in_a_source_reads_as_a_percentage():
    assert untraced_figures("41.7%", ["probability 0.417"]) == []


def test_a_percentage_under_one_is_not_also_read_as_a_probability():
    assert untraced_figures("0.7%", ["moved -0.7%"]) == []
    assert untraced_figures("70%", ["moved -0.7%"]) == ["70%"]
    assert untraced_figures("70%", ["moved 0.7 pp"]) == ["70%"]
    # backing off to the 0.7 inside 0.75% would let the 70 trace again
    assert untraced_figures("70%", ["moved -0.75%"]) == ["70%"]


def test_every_percentage_spelling_is_checked():
    assert untraced_figures("up 3 percentage points", []) == ["3 percentage points"]
    for text in ("3 pct", "3pp", "3 percent", "3 percentage", "3 percentage-point"):
        assert untraced_figures(text, []) == [text]


def test_counts_scores_wind_and_points_are_not_figures():
    assert untraced_figures("won 7 of 10, 24-17, wind 18 mph, spread -3.5, total 44.5", []) == []


def test_a_figure_cited_twice_is_named_once():
    assert untraced_figures("3.1% and 3.1%", []) == ["3.1%"]


def test_a_typographic_minus_reads_as_a_minus():
    assert untraced_figures("Bills at \u2212140", ["fanduel +140"]) == ["-140"]
    for sign in ("\u2010", "\u2011", "\u2012", "\u2013", "\u2212", "\ufe63", "\uff0d"):
        assert untraced_figures(f"Bills at {sign}140", ["fanduel -140"]) == []
        assert untraced_figures("Bills at -140", [f"fanduel {sign}140"]) == []


def test_a_typographic_plus_reads_as_a_plus():
    assert untraced_figures("Bills at \uff0b145", ["fanduel +140"]) == ["+145"]
    for sign in ("\ufe62", "\uff0b"):
        assert untraced_figures(f"Bills at {sign}140", ["fanduel +140"]) == []
        assert untraced_figures("Bills at +140", [f"fanduel {sign}140"]) == []


def test_a_percentage_does_not_trace_across_two_sources():
    assert untraced_figures("5%", ["edge 5", "% of the field"]) == ["5%"]


def test_a_line_break_ends_a_source_percentage_but_not_a_cited_one():
    assert untraced_figures("5%", ["edge 5\n% of the field"]) == ["5%"]
    assert untraced_figures("edge 5\n%", []) == ["5\n%"]
