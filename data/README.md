# Local data

Download the official 2025 archive from:
https://donnees.roulez-eco.fr/opendata/annee/2025

Save it here as `2025.zip` if you want to reuse a local copy. The counter can
also download a temporary copy automatically. Do not commit data or archives.
Record the archive checksum alongside counting results for reproducibility.

Documentation/license information:
https://www.prix-carburants.gouv.fr/index.php/rubrique/opendata/

`counts_2025.json` records the first exact-Decimal audit; `counts_2025_cleaned.json`
also removes conflicting prices at a common station/fuel/timestamp. Use the
cleaned audit with the shared feature pipeline. `processed_v1/manifest.json`
records the archive hash, feature schema, training-only scaling, sample counts,
class weights and dataset hashes. Local generated files remain ignored by Git.
