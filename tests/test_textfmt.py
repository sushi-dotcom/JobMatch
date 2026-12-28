from jobmatch.textfmt import format_description

SAMPLE = ("This Intern position is located in Irvine, California. Please visit Edwards.com for "
          "information. How you will make an impact: Support business unit in data preparation."
          "Utilize natural language processing (NLP) to automate checks.Model development. "
          "What you'll need (Required): Pursuing a degree in Computer Science.Graduation date of "
          "December 2024 or later.Must be in good standing (3.0+ GPA or equivalent).Must not "
          "require sponsorship.")


def test_headings_become_bold_and_items_become_bullets():
    md = format_description(SAMPLE)
    assert "**How you will make an impact**" in md
    assert "**What you'll need (Required)**" in md
    assert "- Utilize natural language processing (NLP) to automate checks." in md
    assert "- Must not require sponsorship." in md
    assert "Edwards.com" in md  # a dot inside a word is not a break


def test_plain_text_becomes_short_paragraphs_and_markdown_is_escaped():
    md = format_description("One. Two. Three. Four *bold*. Five.")
    assert md.count("\n") >= 1 and "\\*bold\\*" in md
    assert format_description("") == ""


def test_long_opening_stays_a_paragraph():
    intro = "We build AI chips and software for the whole stack. " * 5
    md = format_description(intro.strip() + "Own the compiler.Ship features.Mentor engineers.")
    assert not md.startswith("- ") and "- Ship features." in md
