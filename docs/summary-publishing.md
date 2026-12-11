# Publishing native summaries

The optional publisher uses the user's installed Auday Skill for phone access.
The destination is an explicitly selected local sync folder, such as the local
Dropbox directory. The command does not need cloud credentials.

```text
python scripts/publish-markdown.py --sync --skill <installed-skill> --library <paired-profile/library> --destination <local-sync-directory>
```

With `--sync`, the command completes one Auday sync, publishes the verified
local snapshot and refreshes any configured local semantic index. If local
Markdown publication needs recovery, `--recovery-skill <compatible-installation>`
may supply a separate offline library tool. Omitting `--sync` publishes the
already saved snapshot. A separate empty destination and `--preview` can be
used to inspect the output without changing the production receipt.

Each date gets one Markdown file containing the completed daily reflection
followed by saved hourly summaries. Removed source dates, dates with fewer
available summary slots and independently edited files are preserved. Other
dates continue publishing. The JSON result lists protected dates and the
files actually written. Verify cloud synchronization through the sync service
when it is required.
