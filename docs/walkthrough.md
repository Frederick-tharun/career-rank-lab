# VS Code walkthrough

1. Open the repository folder in VS Code. In **Terminal → New Terminal**, run `python3 --version`; use Python 3.11 or newer. Run `python3 -m unittest discover -s tests -v` before editing anything.
2. Start the server with `python3 -m career_rank.web`. Go to `http://127.0.0.1:8000`, search “SQL Power BI” and select Erlangen. Check that results don't escape the city filter. Leave the first terminal running and open a second one for commands.
3. Open `career_rank/web.py`. Find `do_POST`. The form sends the phrase and filters. `perform()` checks the inputs and invokes each search method. `page()` turns the matches into cards.
4. Open `career_rank/search.py`. Start at `tokens()`. Type a Python shell command from the repo root: `python3 -c 'from career_rank.search import tokens; print(tokens("Power BI for teams"))'`. Before hitting Enter, predict which words survive. Now look up how `SearchIndex` counts them and how it treats the title.
5. In `SearchIndex.search()`, find the early `continue`. Try a filter with a city that does not exist. Next follow keyword scoring and the distinct concept route. A useful distinction: retrieval finds candidates; ranking decides which candidates go first.
6. Run `python3 -m career_rank.evaluate --output benchmark.json`. Find `t02` in the output file and in `data/queries.json`. Compare the first two IDs across methods, then explain why the metrics changed even though the same two positive jobs still appeared.
7. For a first code change on a new branch, add **a new dev example** and a test for a phrase that currently fails. Run the tests and dev benchmark, review `git diff`, then decide whether your fix is worth keeping. Leave test cases unchanged to avoid grading your work against the examples you tuned on.

## Start with the real-listing app

Use the setup commands in the repository README. In `catalog.py`, follow `get_board → decode_board → replace_board` to see an official listing turn into a SQLite row. In `product.py`, follow `do_POST → app.search → ranker.results`. In `vector.py`, compare an exact-location query with a query that has no filters: the first searches only the eligible subset; the second can use HNSW when enabled. Change one query and compare results across the keyword and embedding modes before trying to change the scoring formula. Bookmark a role, restart the app, and verify it is still saved.
