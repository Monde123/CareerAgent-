# CareerAgent (v3)

Assistant multi-rôles d'orientation professionnelle, diagnostic adaptatif, planification de montée en compétences, veille marché vérifiée et rédaction de CV factuelle.

## Architecture des 6 agents spécialisés

1. **Diagnostic Specialist** (`generate_diagnostic_questions` + `rate_skill_levels`) — identifie les blocages réels, les contraintes cachées et calibre le niveau sur chaque compétence.
2. **Forensic CV Auditor** (`analyze_cv` + `enrich_profile_with_cv`) — extrait uniquement les compétences explicitement prouvées dans un CV texte, avec citations justificatives, et enrichit le profil.
3. **Career Strategist** (`suggest_roles`) — croise compétences vérifiées, notes de diagnostic, budget, anglais, heures disponibles et appétence au risque pour proposer des rôles différenciés.
4. **Curriculum Architect** (`make_roadmap`) — produit une feuille de route progressive dont la durée et les heures respectent mathématiquement le budget temps/argent disponible.
5. **Grounded Market & Certification Analyst** (`find_opportunities` + `verify_certification_cost`) — interroge Tavily avec cache TTL et vérifie en Python que 100 % des URLs et tarifs cités proviennent des résultats réels.
6. **Fact-Locked ATS CV Writer** (`write_cv`) — rédige un CV ciblé sans jamais inventer d'employeur, de diplôme ou de métrique chiffrée.

## Installation

```bash
pip install -r requirements.txt
cp .env.example .env
```

## Exécution

### Mode démo sans clé API (MOCK déterministe)

```bash
python -m career_agent.cli
```

### Mode interactif complet

```bash
python main.py
```

Configure `GEMINI_API_KEY` (ou `GOOGLE_CLOUD_PROJECT`) pour l'IA réelle et `TAVILY_API_KEY` pour la recherche web réelle dans `.env`.

## Tests isolés (Worst / Middle / Best Cases)

```bash
pytest -v
```

La suite de tests est totalement isolée (aucun appel réseau, aucune clé requise, aucun état partagé entre tests) et couvre explicitement les pires cas, cas médians et cas nominaux sur chaque composant.
