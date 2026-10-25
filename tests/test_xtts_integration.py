from __future__ import annotations

import os
from pathlib import Path

import pytest

from dubber.xtts import XttsSession, XttsVoiceProfile, default_xtts_home

pytestmark = pytest.mark.xtts_integration


def _enabled() -> bool:
    return os.getenv("RUN_DUBBER_XTTS_INTEGRATION") == "1"


@pytest.fixture
def reference_wav() -> Path:
    if not _enabled():
        pytest.skip("Set RUN_DUBBER_XTTS_INTEGRATION=1 for real XTTS tests.")
    value = os.getenv("DUBBER_XTTS_REFERENCE_WAV", "")
    if not value or not Path(value).exists():
        pytest.skip("Set DUBBER_XTTS_REFERENCE_WAV to a real 6–10 s voice reference.")
    return Path(value)


def _session(reference: Path) -> XttsSession:
    profile = XttsVoiceProfile(name="Integration Voice", reference_wav=str(reference))
    return XttsSession(
        home=os.getenv("DUBBER_XTTS_HOME", str(default_xtts_home())),
        device=os.getenv("DUBBER_XTTS_DEVICE", "cpu"),
        profiles={profile.name: profile},
        default_profile=profile.name,
    )


@pytest.mark.parametrize(
    "text",
    [
        "Dnes je krásný den a tohle je běžná česká testovací věta.",
        "Kurva.",
        # Exact test line previously supplied by the user; do not rewrite it.
        "Vystříkej mi plnou pusu zasraným teplým spermatem.",
    ],
)
def test_real_xtts_generates_supplied_czech_text(reference_wav: Path, tmp_path: Path, text: str) -> None:
    output = tmp_path / f"take_{abs(hash(text))}.wav"
    with _session(reference_wav) as session:
        take = session.synthesize(
            text,
            output,
            target_seconds=5.0,
            voice_profile="Integration Voice",
            speed=1.0,
        )

    assert output.exists()
    assert output.stat().st_size > 1000
    assert take.provider_id == "xtts"
    assert take.device in {"cpu", "cuda"}


def test_real_xtts_female_and_male_reference_profiles(tmp_path: Path) -> None:
    if not _enabled():
        pytest.skip("Real XTTS integration disabled.")

    female = Path(os.getenv("DUBBER_XTTS_FEMALE_WAV", ""))
    male = Path(os.getenv("DUBBER_XTTS_MALE_WAV", ""))
    if not female.exists() or not male.exists():
        pytest.skip("Set DUBBER_XTTS_FEMALE_WAV and DUBBER_XTTS_MALE_WAV.")

    profiles = {
        "Female 1": XttsVoiceProfile(name="Female 1", reference_wav=str(female)),
        "Male 1": XttsVoiceProfile(name="Male 1", reference_wav=str(male)),
    }
    session = XttsSession(
        home=os.getenv("DUBBER_XTTS_HOME", str(default_xtts_home())),
        device=os.getenv("DUBBER_XTTS_DEVICE", "cpu"),
        profiles=profiles,
        default_profile="Female 1",
    )

    with session:
        for name in profiles:
            output = tmp_path / f"{name.replace(' ', '_')}.wav"
            session.synthesize(
                "Toto je test hlasového profilu.",
                output,
                target_seconds=3.0,
                voice_profile=name,
            )
            assert output.exists()
            assert output.stat().st_size > 1000
