"""Assistant RAG + agent sur les fiches Service-Public.fr Entreprendre."""
import sys

# La console Windows utilise souvent cp1252 : on force l'UTF-8 pour que les accents, « ≈ », « € »…
# ne fassent pas planter les print().
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
