# Put it online for free

The gateway fits Render's free plan: 512 MB of memory, no card, and it sleeps after 15 quiet minutes. The first request
after that waits while it wakes up.

1. Put this folder in a GitHub repository.
2. Sign in to [Render](https://render.com) with GitHub, choose **New**, then **Blueprint**, and pick the repository. Render
   reads `render.yaml` and builds the Dockerfile.
3. Fill in the secrets it asks for. `PROVIDER_API_KEY` is your model provider's key. Type it in Render only, never in a file.
4. Open `/health` on the address Render gives you. It should answer `ok`.
5. Open the address itself and click a recorded question. This works without any key.
6. Ask your own question on the page. Visitors share 30 of them a day (`OPEN_REQUESTS_PER_DAY` in `render.yaml`). With the
   gateway key from Render's **Environment** page there is no such limit.

If the build fails, copy the last 20 lines of the log.

To give each person a key of their own, add `USER_KEYS` with a value such as `asha:key1:5, ravi:key2`. The number is a monthly budget in dollars and may be left out.

To send programming tasks always to the strong model, add `ALWAYS_STRONG` with the value `code` under **Environment**.

Two things to know before sharing the link:

- Keep the access key set. Without it, anyone could use up your provider's limit.
- The free disk is wiped at every restart, so the dashboard starts again from zero.
