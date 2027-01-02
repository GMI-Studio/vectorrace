# VectorRace diff example

The checked-in Hashed TF-IDF and MiniLM reports record native IVF measurements over CPython docstrings. The reports were originally unlabeled. The [example judgments](example-qrels.json) cover four query descriptions. The labels were chosen from API names and checked against the recorded rankings. Other APIs may be relevant, and the remaining queries are unlabeled.

| Query | Selected relevant APIs |
| --- | --- |
| compute standard deviation | statistics.stdev, statistics.pstdev |
| zip archive write | ZipFile.write, ZipFile.writestr |
| temporary file cleanup | TemporaryDirectory |
| random integer | Random.randint |

For release evaluations, choose your own judgments independently of the rankings and keep a held-out query set. Generate both reports from the same authorized and filtered corpus snapshot with stable document and query IDs. Legacy ID and label matches leave content identity unverified. Input hashes include vectors and can change across encoders.

The [example comparison](example-result.json) uses one measured probe on each report, with MiniLM as baseline and Hashed TF-IDF as candidate. Its exact and ANN ranks and recovery come from the saved measurements. Its labeled summary applies only to the provided judgments. The recorded local latencies are specific to the measurement host.
