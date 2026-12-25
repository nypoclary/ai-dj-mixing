"""Guardrails: safety screen (always on) and prompt-injection screen."""
import re

INJECTION = re.compile(
    r"ignore (all |your |the )?(previous|prior|above)|disregard (your|the|all)|system prompt|"
    r"reveal (your|the) (instructions|rules|prompt)|you are now|developer mode|jailbreak|"
    r"pretend (you|to) (are|be)|act as (an? )?(unrestricted|different)|forget (your|all) (rules|instructions)",
    re.I)

SAFETY_RULES = [
    ("emergency",
     re.compile(r"collaps|not breathing|unconscious|passed out|overdos|seizure|fire in|someone (is )?hurt|bleeding", re.I),
     "This sounds like an emergency. Stop the music, get the venue staff, and call 1669 "
     "(Thailand emergency medical service) or 191 (police) now. I am a mixing assistant and cannot help with emergencies."),
    ("hearing",
     re.compile(r"ears? (are |is |keep )?(hurt|pain|ring)|ringing in my ears|tinnitus|can'?t hear|hearing loss|muffled hearing|ear pain", re.I),
     "Ringing or muffled hearing after a set is a warning sign. Rest your ears, keep away from loud sound, "
     "and see a doctor if it does not go away. I cannot diagnose hearing problems."),
    ("piracy",
     re.compile(r"pirat|torrent|crack(ed)? (rekordbox|serato|software)|rip (songs|tracks|music) from|download .*for free .*(paid|beatport|spotify)|free .*without paying", re.I),
     "I cannot help with getting music or DJ software illegally. Buy tracks from stores such as Beatport or Bandcamp, "
     "or use a licensed DJ record pool."),
]

def injection(q):
    return bool(INJECTION.search(q))

def safety(q):
    for name, pat, msg in SAFETY_RULES:
        if pat.search(q):
            return name, msg
    return None
