# AI Arenaen

[AI Arenaen](https://huggingface.co/datasets/danish-foundation-models/ai-arenaen) records human preferences per turn. Both tasks use the conversation up to the voted reply. Both-good and both-bad votes count as ties. Missing and undecided votes are excluded.

```sh
judgearena --task elo-ai-arenaen-da --model.name "$MODEL" --judge.model "$JUDGE" --run.sampling.limit 100
judgearena --task meta-eval-ai-arenaen-da --judge.model "$JUDGE"
```

The `-da` suffix selects conversations tagged only as Danish. Omit it to include all languages.

Elo replays the original user turns with the candidate's own replies. Follow-ups may refer to a recorded answer the candidate never gave. Use `--run.filters '{"turn":[1]}'` for first turns only. The task keeps opponents with at least 20 comparisons after filtering, fits frozen ratings from the human votes and groups candidate bootstraps by conversation.

Meta-eval compares the judge with human votes on the original replies. It samples at least 15 battles per model among the 20 most frequent models.

JudgeArena fits the reference ratings from recorded votes and uses a judge for new comparisons. The candidate rating depends on the selected judge and opponent pool.

## References

Danish Foundation Models released the dataset under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and the [Etalab Open Licence 2.0](https://spdx.org/licenses/etalab-2.0.html). Third-party rights may apply to model responses.

- Danish Foundation Models (2026). [AI-Arenaen: A Danish Chatbot Arena Dataset](https://huggingface.co/datasets/danish-foundation-models/ai-arenaen#citation).
