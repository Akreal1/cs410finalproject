def top_matches(retriever, flags, limit=8):
    matches = []
    for flag in flags:
        results = retriever.search(flag["query"], k=1)
        if results:
            matches.append((flag, results[0]))
    matches.sort(key=lambda match: -match[1].score)
    return matches[:limit]


def group_by_clause(matches):
    grouped = {}
    for flag, result in matches:
        key = (result.chunk.start, result.chunk.end)
        grouped.setdefault(key, (result.chunk, []))[1].append(flag["name"])
    return list(grouped.values())
