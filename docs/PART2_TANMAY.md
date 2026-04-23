# Part 2 — Streaming Ingestion (Tanmay)

## What you own
- `scripts/docker-compose.kafka.yml` — Kafka deployment (KRaft mode, no Zookeeper)
- `ingestion/` — everything
  - `producer.py` — `DocumentProducer` wrapping kafka-python
  - `batch_loader.py` — bulk load from JSONL, via Kafka or direct gRPC
  - `streaming_producer.py` — rate-paced producer for the live demo
  - `wikipedia_loader.py` — convert wikiextractor output to our Document schema
- `worker/kafka_consumer.py` — consumer thread embedded in each worker

## What you depend on from others
- `proto/search.proto` from Juman (locked Week 1)
- Worker gRPC server running (for `--mode grpc` path of batch_loader). Juman is responsible for that; your code just calls it.

## Deploying Kafka on Jetstream2

On VM0 (or dedicated Kafka VM):
```bash
# Edit scripts/docker-compose.kafka.yml — replace KAFKA_ADVERTISED_HOST with
# the private IP of this VM
sed -i "s/KAFKA_ADVERTISED_HOST/$(hostname -I | awk '{print $1}')/" \
    scripts/docker-compose.kafka.yml

docker compose -f scripts/docker-compose.kafka.yml up -d
docker compose -f scripts/docker-compose.kafka.yml logs -f kafka
```

Verify:
```bash
docker exec -it search-kafka kafka-topics.sh \
    --bootstrap-server localhost:9092 --list
# should show "documents"
```

## How to verify your part works

```bash
# 1. Start workers with Kafka enabled (default)
SHARD_ID=0 bash scripts/run_worker.sh
# ... on other VMs

# 2. Start coordinator
bash scripts/run_coordinator.sh

# 3. Stream a file via Kafka
python -m ingestion.batch_loader --path data/wiki.jsonl --mode kafka --limit 1000

# 4. Within seconds, verify docs landed:
curl http://coordinator:8000/stats
# total_docs should climb to ~1000
```

## Benchmark for the report

```bash
python -m benchmarks.bench_ingestion --path data/wiki.jsonl --limit 50000 \
    --out results/ingestion.csv
```

Measures end-to-end latency: `producer.send()` → document queryable.
Report both `send_docs_per_sec` (producer throughput) and `e2e_docs_per_sec`
(true ingestion throughput including worker indexing).

## Gotcha: broadcast vs partition mode

`worker/kafka_consumer.py` supports two modes (pick one, document the choice):

- **broadcast** (default): every worker subscribes to the topic; filters messages in code using `shard_for(doc_id, num_shards)`. Simple. Each worker processes 100% of traffic to filter 33% in a 3-worker cluster.
- **partition**: topic has `num_partitions == num_shards`; each worker manually assigns itself its partition. Kafka does the routing. More efficient but requires producer to set the partition key correctly (our `DocumentProducer` already does this).

For the final demo use `partition` mode — it's what a real deployment would do. For quick iteration use `broadcast` (no topic-partition mismatch pain).
