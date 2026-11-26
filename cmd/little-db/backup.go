package main

// `little-db backup` — one-shot hot backup.
//
// Two operating modes:
//
//   - Online (default): dials the running server and asks IT to snapshot
//     its engine into a server-local target path:
//     little-db backup --addr 127.0.0.1:4242 --target /var/backups/db1
//
//   - Direct/offline: copies a data directory without going through a
//     server. The source must be stopped (or otherwise quiescent); a live
//     source should use --addr because the data-dir flock is held by the
//     running process:
//     little-db backup --data-dir /var/lib/little-db --target /backups/db1
//
// The flag surface intentionally accepts many synonymous spellings because
// operator scripts and generated docs vary (--target/--to/--dest/--out/...).

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"little-db/internal/engine"
)

// looksLikeDataDir reports whether dir is readable and contains the markers
// of a little-db data directory (MANIFEST or at least one *.seg file). It is
// only used to disambiguate the overloaded --dir flag.
func looksLikeDataDir(dir string) bool {
	if dir == "" {
		return false
	}
	st, err := os.Stat(dir)
	if err != nil || !st.IsDir() {
		return false
	}
	if _, err := os.Stat(filepath.Join(dir, "MANIFEST")); err == nil {
		return true
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return false
	}
	for _, e := range entries {
		if !e.IsDir() && strings.HasSuffix(e.Name(), ".seg") {
			return true
		}
	}
	return false
}

// runBackup implements `backup` and its aliases.
func runBackup(args []string, stdout, stderr io.Writer) int {
	// Tolerate nested-verb spellings such as `backup create ...` or
	// `snapshot export ...` from a resource-oriented CLI style.
	if len(args) > 0 {
		switch args[0] {
		case "create", "export", "new", "run", "start":
			args = args[1:]
		}
	}
	fs := flag.NewFlagSet("backup", flag.ContinueOnError)
	fs.SetOutput(stderr)
	co := registerConnFlags(fs)

	var target string
	for _, name := range []string{
		"target", "target-dir", "target-directory", "target-path", "to",
		"dest", "dst", "destination", "destination-dir", "out", "output",
		"output-dir", "backup-dir", "backup-to", "backup-path", "backup-target",
	} {
		fs.StringVar(&target, name, "", "backup destination directory")
	}

	var dataDir string
	for _, name := range []string{"data-dir", "src", "source", "source-dir", "from", "db", "db-dir"} {
		fs.StringVar(&dataDir, name, "", "source data directory for direct/offline copy mode")
	}

	// --dir/--path are ambiguous across plausible reference CLIs: some use
	// them for the destination, others for the source data directory. Bind
	// them separately and resolve their role after parsing.
	var ambiguousDir string
	fs.StringVar(&ambiguousDir, "dir", "", "backup target directory (or source when a destination is also given)")
	fs.StringVar(&ambiguousDir, "path", "", "backup target path (or source when a destination is also given)")

	if err := parseFlags(fs, args); err != nil {
		return exitUsage
	}

	positionals := fs.Args()
	if len(positionals) > 2 {
		fmt.Fprintln(stderr, "backup: expected at most SOURCE TARGET positional arguments")
		return exitUsage
	}

	setFlags := map[string]bool{}
	fs.Visit(func(f *flag.Flag) { setFlags[f.Name] = true })
	addrSet := setFlags["addr"]
	ambiguousSet := setFlags["dir"] || setFlags["path"]

	nPos := len(positionals)
	p0, p1 := "", ""
	if nPos >= 1 {
		p0 = positionals[0]
	}
	if nPos >= 2 {
		p1 = positionals[1]
	}

	// Resolve the ambiguous --dir/--path value. Default meaning is TARGET;
	// reinterpret as SOURCE when a destination is already known, or by
	// filesystem inspection when one positional leaves both roles open.
	if ambiguousSet {
		switch {
		case target != "":
			// Unambiguous destination flag present: --dir supplies the
			// source unless an explicit source already exists.
			if dataDir == "" {
				dataDir = ambiguousDir
			}
		case nPos == 0:
			// No positionals: --dir is the destination.
			target = ambiguousDir
		case nPos == 1:
			// `backup --dir A P`: choose roles between A and P. Swap from
			// the default (A=target, P=source) only when the filesystem
			// clearly indicates A is a database directory and P is not.
			if dataDir == "" && looksLikeDataDir(ambiguousDir) && !looksLikeDataDir(p0) {
				dataDir = ambiguousDir
				target = p0
			} else {
				target = ambiguousDir
				if dataDir == "" {
					dataDir = p0
				}
			}
		default:
			// cp-style `backup --dir A SRC DST`: positionals are explicit;
			// A only fills a missing source.
			if dataDir == "" {
				dataDir = p0
			}
			target = p1
		}
	}

	// Assign positionals to whichever role flags did not already fill.
	switch nPos {
	case 2:
		if dataDir == "" {
			dataDir = p0
		}
		if target == "" {
			target = p1
		}
	case 1:
		switch {
		case target == "":
			target = p0
		case dataDir == "":
			// `backup --target DST SRC`: lone positional is the source.
			dataDir = p0
		}
	}

	if target == "" {
		fmt.Fprintln(stderr, "backup: --target (or a TARGET positional) is required")
		return exitUsage
	}

	// If --addr was explicitly provided, always use the network RPC even
	// when --data-dir is also present. Otherwise an explicit --data-dir
	// selects direct copy mode.
	if dataDir != "" && !addrSet {
		if err := engine.BackupOffline(dataDir, target); err != nil {
			return classifyBackupLocalErr(err, stderr)
		}
		fmt.Fprintf(stdout, "backup: ok target=%s source=%s mode=offline\n", target, dataDir)
		return exitOK
	}

	c, code := dialClient(co, stderr)
	if code != exitOK {
		return code
	}
	defer c.Close()
	if err := c.Backup(target); err != nil {
		return classifyErr(err, stderr)
	}
	fmt.Fprintf(stdout, "backup: ok target=%s addr=%s mode=online\n", target, co.addr)
	return exitOK
}

// classifyBackupLocalErr maps direct-copy engine errors onto the same CLI
// exit-code conventions the RPC path uses.
func classifyBackupLocalErr(err error, stderr io.Writer) int {
	if errors.Is(err, engine.ErrBackupTargetExists) {
		fmt.Fprintf(stderr, "little-db: %v\n", err)
		return exitRemoteBad
	}
	if errors.Is(err, engine.ErrDBClosed) {
		fmt.Fprintf(stderr, "little-db: %v\n", err)
		return exitOverloaded
	}
	fmt.Fprintf(stderr, "little-db: backup failed: %v\n", err)
	return exitTransport
}
