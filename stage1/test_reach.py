from reach import chunk, classify, plain

A, B, NEW = ("a.md", "old a"), ("b.md", "old b"), ("new.md", "new text")


def test_new_page_with_unchanged_sources_is_the_gap():
    texts = {"old a", "old b"}, {"old a", "old b", "new text"}
    assert classify([A, B], [A, NEW], texts, set()) == (False, False, True)


def test_edit_elsewhere_on_a_source_page_fires_page_but_not_passage():
    texts = {"old a", "x"}, {"old a", "y"}
    assert classify([A], [A], texts, {"a.md"}) == (True, False, False)


def test_edited_source_passage_fires_both():
    texts = {"old a"}, {"new a"}
    assert classify([A], [("a.md", "new a")], texts, {"a.md"}) == (True, True, True)


def test_chunk_splits_on_headings():
    a, b = "# One\n\n" + "x" * 50, "## Two\n\n" + "y" * 50
    assert chunk(a + "\n\n" + b) == [a, b]


def test_plain_ignores_markup_but_not_words():
    old = "# Path\n\n!!! tip\n    Use <abbr title='x'>it</abbr>\n\n{!../../../docs_src/a/tutorial001.py!}"
    new = "# Path { #path }\n\n/// tip\n\nUse it\n\n{* ../../docs_src/a/tutorial001.py hl[6:7] *}"
    assert plain(old) == plain(new) != plain(new + " now")
