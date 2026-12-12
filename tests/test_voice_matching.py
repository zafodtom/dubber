from dubber.voice_matching import match_project_voice


def test_project_name_selects_existing_speaker_profile():
    names = ["Beauty Ray", "Goddess Evie", "Another"]
    assert match_project_voice("Goddess Evie - A True Little Sissy", names) == "Goddess Evie"
    assert match_project_voice("Beauty_Ray - Sample.mp4", names) == "Beauty Ray"


def test_project_name_requires_complete_word_not_substring():
    assert match_project_voice("Evier video", ["Evie"]) is None
    assert match_project_voice("Eve-test", ["Eve"]) == "Eve"


def test_project_name_tie_is_not_guessed():
    assert match_project_voice("Eva and Ada", ["Eva", "Ada"]) is None
    assert match_project_voice("Ray / Goddess Evie", ["Ray", "Goddess Evie"]) == "Goddess Evie"


def test_project_name_without_match_keeps_user_choice():
    assert match_project_voice("other", ["Goddess Evie"]) is None
