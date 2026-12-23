# OpenUltron memory backup and restore

OpenUltron stores conversation history and notes in SQLite at
`~/.openultron/memory.sqlite3`. Back up this file with SQLite's online backup
API rather than copying a live database file.

## Create a backup

```bash
python -m openultron.memory_backup backup
```

Or choose explicit paths:

```bash
python -m openultron.memory_backup backup --db ~/.openultron/memory.sqlite3 --output ./openultron-memory.bak
```

## Restore a backup

```bash
python -m openultron.memory_backup restore ./openultron-memory.bak
```

Before replacing an existing database, restore creates a timestamped
`.before-restore-*.bak` safety copy. It checks SQLite integrity and verifies
that the required `history` and `notes` tables exist. Keep backups private:
they contain conversation history and personal notes. Store them somewhere
secure and do not commit them to Git.
