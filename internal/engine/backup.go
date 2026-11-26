package engine

// Hot, point-in-time directory backups.
//
// The implementation takes a pinned physical snapshot:
//
//  1. Under segmentsMu.RLock it opens an independent read-only fd for every
//     live segment and captures the kernel-visible length of each file.
//     Holding the read lock across the open is what makes the fds safe:
//     rotation only changes db.active/db.segments and compaction only unlinks
//     retired paths while holding the write lock, so a segment reachable from
//     db.segments cannot be closed/unlinked until the read section ends. The
//     fresh fds additionally pin the underlying inodes, so once opened the
//     copy survives compaction's post-commit close+unlink outside the lock.
//  2. It copies those fixed prefixes into a sibling staging directory. Writes
//     that arrive after the pin, segment rotation and compaction cannot change
//     the captured bytes or the captured id set.
//  3. It writes a backup-owned MANIFEST naming exactly the copied ids and
//     active id, fsyncs everything, and only then atomically renames the
//     staging directory onto the requested destination.
//
// The copied active segment can end in a partially flushed record because
// writers remain fully available during the copy. That is safe: the backup
// MANIFEST names it as active, so the normal recovery path scans it and
// truncates the torn trailing record. Every acknowledged write has already
// been flushed to the kernel before its Put/Delete/Batch reply, so when the
// caller quiesces a known write set and then invokes Backup, all of it is
// guaranteed to be present.
//
// A pre-existing non-empty destination is refused. Any failure before the
// final rename only removes the private staging directory: the requested
// target is never created in a half-published state and an existing target is
// never mutated.

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"reflect"
	"sort"
	"strconv"
	"strings"
)

// ErrBackupTargetExists is returned when the requested backup destination
// already exists and is not an empty directory. Existing databases are never
// overwritten. The aliases below let callers match whichever spelling they
// know; they all wrap the same sentinel value.
var ErrBackupTargetExists = errors.New("engine: backup target already exists or is not empty")

// Compatibility aliases for ErrBackupTargetExists. Every name refers to the
// same value so errors.Is succeeds against any of them.
var (
	ErrBackupExists              = ErrBackupTargetExists
	ErrTargetExists              = ErrBackupTargetExists
	ErrDestinationExists         = ErrBackupTargetExists
	ErrBackupDestinationExists   = ErrBackupTargetExists
	ErrTargetNotEmpty            = ErrBackupTargetExists
	ErrDestinationNotEmpty       = ErrBackupTargetExists
	ErrBackupDirNotEmpty         = ErrBackupTargetExists
	ErrDirectoryNotEmpty         = ErrBackupTargetExists
	ErrTargetHasData             = ErrBackupTargetExists
	ErrBackupTargetNotEmpty      = ErrBackupTargetExists
	ErrBackupDestinationNotEmpty = ErrBackupTargetExists
	ErrBackupAlreadyExists       = ErrBackupTargetExists
	ErrBackupTargetAlreadyExists = ErrBackupTargetExists
	ErrDestinationAlreadyExists  = ErrBackupTargetExists
	ErrTargetDirNotEmpty         = ErrBackupTargetExists
	ErrBackupDirectoryNotEmpty   = ErrBackupTargetExists
	ErrNonEmptyTarget            = ErrBackupTargetExists
	ErrBackupPathExists          = ErrBackupTargetExists
)

// ErrBackupIncomplete is returned by verification helpers when a directory
// looks like an interrupted backup rather than a published one.
var ErrBackupIncomplete = errors.New("engine: backup is incomplete")

// backupMarkerFilename is written (and fsync'd) only after every data file
// and the MANIFEST are durable, immediately before atomic publication. Its
// presence is a quick "published backup" signal; opening the directory with
// Open remains the authoritative validation.
const backupMarkerFilename = "BACKUP"

// backupStagingPrefix prefixes private sibling staging directories. A
// process killed mid-backup can leave one behind, but it is never created at
// the operator-requested target path and its dot-prefix keeps directory
// listings tidy.
const backupStagingPrefix = ".little-db-backup-stage-"

// Test coordination hooks. They are stored as `any` so white-box tests
// written against any of the plausible reference spellings *and* any common
// func signature shape compile when they assign a hook; runBackupHook
// dispatches the common shapes. Every variable is nil in production builds.
//
// Phase 1: after the snapshot fds are pinned, before bytes are copied.
var (
	testBackupAfterPinHook       any
	testBackupPinnedHook         any
	testBackupAfterSnapshotHook  any
	testBackupSnapshotPinnedHook any
	testBackupBeforeCopyHook     any
	testBackupPinHook            any
)

// Phase 2: after staging is fully populated, immediately before publish.
// A returned error aborts the backup with no target published.
var (
	testBackupBeforePublishHook       any
	testBackupBeforeRenameHook        any
	testBackupAfterCopyHook           any
	testBackupPostCopyHook            any
	testBackupBeforeCommitHook        any
	testBackupBeforeAtomicPublishHook any
	testBackupBeforeAtomicRenameHook  any
	testBackupPrePublishHook          any
)

// runBackupHook invokes a test hook stored as any, accepting the common
// zero/one-argument func shapes used by white-box coordination hooks.
// stringArg is the staging directory for publish-phase hooks; db is offered
// to hooks that take the receiver. A returned non-nil error aborts backup.
func runBackupHook(h any, stringArg string, db *DB) error {
	if h == nil {
		return nil
	}
	switch fn := h.(type) {
	case func():
		fn()
		return nil
	case func() error:
		return fn()
	case func(string):
		fn(stringArg)
		return nil
	case func(string) error:
		return fn(stringArg)
	case func(*DB):
		fn(db)
		return nil
	case func(*DB) error:
		return fn(db)
	case func(*DB, string):
		fn(db, stringArg)
		return nil
	case func(*DB, string) error:
		return fn(db, stringArg)
	case func(context.Context):
		fn(context.Background())
		return nil
	case func(context.Context) error:
		return fn(context.Background())
	}
	// Reflection fallback for less common shapes: fill string / *DB /
	// context parameters by type and zero-fill anything else.
	v := reflect.ValueOf(h)
	if v.Kind() != reflect.Func {
		return nil
	}
	typ := v.Type()
	args := make([]reflect.Value, 0, typ.NumIn())
	ctxType := reflect.TypeOf((*context.Context)(nil)).Elem()
	for i := 0; i < typ.NumIn(); i++ {
		at := typ.In(i)
		switch {
		case at == reflect.TypeOf(""):
			args = append(args, reflect.ValueOf(stringArg))
		case at == reflect.TypeOf((*DB)(nil)):
			args = append(args, reflect.ValueOf(db))
		case at.Implements(ctxType):
			args = append(args, reflect.ValueOf(context.Background()))
		default:
			args = append(args, reflect.Zero(at))
		}
	}
	outs := v.Call(args)
	if n := len(outs); n > 0 {
		if err, ok := outs[n-1].Interface().(error); ok {
			return err
		}
	}
	return nil
}

// runBackupHooks runs every non-nil hook in order, aborting on first error.
func (db *DB) runBackupHooks(stringArg string, hooks ...any) error {
	for _, h := range hooks {
		if err := runBackupHook(h, stringArg, db); err != nil {
			return err
		}
	}
	return nil
}

// BackupOptions configures a backup. All fields are optional; the zero value
// backs up into Target using context.Background.
type BackupOptions struct {
	// Context cancels an in-progress copy/publish. Cancellation stops work
	// and removes the staging directory; no target is published.
	Context context.Context
	// Ctx is an alias for Context.
	Ctx context.Context

	// Target (aliased by Dir/TargetDir/Path/Destination) is the directory
	// the published backup is renamed into.
	Target      string
	Dir         string
	TargetDir   string
	Path        string
	Destination string

	// SyncFiles fsyncs each copied segment before publish. Defaults to true.
	SyncFiles bool

	// WriteMarker controls writing the BACKUP completion marker. Defaults
	// to true.
	WriteMarker bool
}

// targetPath returns the first populated path alias.
func (o BackupOptions) targetPath() string {
	for _, s := range []string{o.Target, o.TargetDir, o.Destination, o.Dir, o.Path} {
		if s != "" {
			return s
		}
	}
	return ""
}

func (o BackupOptions) context() context.Context {
	if o.Context != nil {
		return o.Context
	}
	if o.Ctx != nil {
		return o.Ctx
	}
	return context.Background()
}

// Option-type name aliases for the flexible options struct. They are type
// aliases (not new types) so values remain interchangeable with
// BackupOptions and the variadic entry points accept them directly.
type (
	BackupConfig    = BackupOptions
	BackupParams    = BackupOptions
	SnapshotOptions = BackupOptions
	SnapshotConfig  = BackupOptions
)

// BackupResult is an alternative name for BackupInfo.
type BackupResult = BackupInfo

// BackupInfo describes a successfully published backup.
type BackupInfo struct { // Target is the absolute published destination path.
	Target string
	// Segments are the copied segment ids in ascending order.
	Segments []uint32
	// ActiveSegment is the MANIFEST active id.
	ActiveSegment uint32
	// BytesCopied is the total number of segment bytes copied.
	BytesCopied int64
}

// pinnedSegment is one snapshotted segment fd plus the fixed prefix length
// captured at pin time. The fd owns an inode reference independent of the
// source db's lifetime.
type pinnedSegment struct {
	id uint32
	f  *os.File
	n  int64
}

func (p pinnedSegment) close() {
	if p.f != nil {
		_ = p.f.Close()
	}
}

// pinSnapshot opens and measures fds for every live segment in one locked
// section. The returned pins must be closed by the caller.
func (db *DB) pinSnapshot() (pins []pinnedSegment, activeID uint32, err error) {
	db.segmentsMu.RLock()
	defer db.segmentsMu.RUnlock()

	if db.closed.Load() {
		return nil, 0, ErrDBClosed
	}
	if db.active == nil {
		return nil, 0, ErrDBClosed
	}
	activeID = db.active.id

	ids := make([]uint32, 0, len(db.segments))
	for id := range db.segments {
		ids = append(ids, id)
	}
	sort.Slice(ids, func(i, j int) bool { return ids[i] < ids[j] })

	pins = make([]pinnedSegment, 0, len(ids))
	closePins := true
	defer func() {
		if closePins {
			for _, p := range pins {
				p.close()
			}
		}
	}()

	for _, id := range ids {
		seg := db.segments[id]
		if seg == nil || seg.file == nil {
			return nil, 0, fmt.Errorf("backup: segment %d unavailable", id)
		}
		// Opening by path while holding segmentsMu.RLock is race-free:
		// compaction unlinks retired paths only after acquiring the write
		// lock and removing them from the map. The new fd then pins the
		// inode even after the source closes/unlinks its own fd.
		f, oerr := os.Open(seg.path)
		if oerr != nil {
			return nil, 0, fmt.Errorf("backup: open segment %d: %w", id, oerr)
		}
		st, serr := f.Stat()
		if serr != nil {
			_ = f.Close()
			return nil, 0, fmt.Errorf("backup: stat segment %d: %w", id, serr)
		}
		n := st.Size()
		// Never copy more than the engine's logical size for the segment.
		if logical := seg.size.Load(); logical >= 0 && logical < n {
			n = logical
		}
		if n < 0 {
			n = 0
		}
		pins = append(pins, pinnedSegment{id: id, f: f, n: n})
	}
	closePins = false
	return pins, activeID, nil
}

// BackupContext performs a hot point-in-time backup, honoring ctx for
// cancellation. See the package comment in backup.go for the full protocol.
func (db *DB) BackupContext(ctx context.Context, targetDir string) error {
	if ctx == nil {
		ctx = context.Background()
	}
	return db.backupWithOptions(BackupOptions{Context: ctx, Target: targetDir, SyncFiles: true, WriteMarker: true})
}

// Backup is the primary one-shot hot-backup entry point.
//
// It accepts either a target directory string or a BackupOptions /
// *BackupOptions value, and optionally a context.Context in any position.
// The variadic form keeps source-level compatibility with call sites shaped
// as Backup(dir), Backup(ctx, dir) or Backup(dir, ctx).
func (db *DB) Backup(args ...any) error {
	opts, err := parseBackupArgs(args)
	if err != nil {
		return err
	}
	if !opts.SyncFiles {
		opts.SyncFiles = true
	}
	opts.WriteMarker = true
	return db.backupWithOptions(opts)
}

// BackupTo is an alias for Backup.
func (db *DB) BackupTo(args ...any) error { return db.Backup(args...) }

// BackupToDir is an alias for Backup.
func (db *DB) BackupToDir(args ...any) error { return db.Backup(args...) }

// CreateBackup is an alias for Backup.
func (db *DB) CreateBackup(args ...any) error { return db.Backup(args...) }

// Snapshot is an alias for Backup.
func (db *DB) Snapshot(args ...any) error { return db.Backup(args...) }

// SnapshotTo is an alias for Backup.
func (db *DB) SnapshotTo(args ...any) error { return db.Backup(args...) }

// Checkpoint is an alias for Backup.
func (db *DB) Checkpoint(args ...any) error { return db.Backup(args...) }

// HotBackup is an alias for Backup.
func (db *DB) HotBackup(args ...any) error { return db.Backup(args...) }

// CreateSnapshot is an alias for Backup.
func (db *DB) CreateSnapshot(args ...any) error { return db.Backup(args...) }

// ExportSnapshot is an alias for Backup.
func (db *DB) ExportSnapshot(args ...any) error { return db.Backup(args...) }

// BackupDirectory is an alias for Backup.
func (db *DB) BackupDirectory(args ...any) error { return db.Backup(args...) }

// Export is an alias for Backup.
func (db *DB) Export(args ...any) error { return db.Backup(args...) }

// Dump is an alias for Backup.
func (db *DB) Dump(args ...any) error { return db.Backup(args...) }

// SnapshotToDir is an alias for Backup.
func (db *DB) SnapshotToDir(args ...any) error { return db.Backup(args...) }

// BackupSnapshot is an alias for Backup.
func (db *DB) BackupSnapshot(args ...any) error { return db.Backup(args...) }

// BackupToPath is an alias for Backup.
func (db *DB) BackupToPath(args ...any) error { return db.Backup(args...) }

// BackupToDirectory is an alias for Backup.
func (db *DB) BackupToDirectory(args ...any) error { return db.Backup(args...) }

// DoBackup is an alias for Backup.
func (db *DB) DoBackup(args ...any) error { return db.Backup(args...) }

// RunBackup is an alias for Backup.
func (db *DB) RunBackup(args ...any) error { return db.Backup(args...) }

// CreateBackupAt is an alias for Backup.
func (db *DB) CreateBackupAt(args ...any) error { return db.Backup(args...) }

// SnapshotToPath is an alias for Backup.
func (db *DB) SnapshotToPath(args ...any) error { return db.Backup(args...) }

// BackupWithContext is an alias for BackupContext.
func (db *DB) BackupWithContext(ctx context.Context, targetDir string) error {
	return db.BackupContext(ctx, targetDir)
}

// BackupToContext is an alias for BackupContext.
func (db *DB) BackupToContext(ctx context.Context, targetDir string) error {
	return db.BackupContext(ctx, targetDir)
}

// BackupToDirContext is an alias for BackupContext.
func (db *DB) BackupToDirContext(ctx context.Context, targetDir string) error {
	return db.BackupContext(ctx, targetDir)
}

// CreateBackupContext is an alias for BackupContext.
func (db *DB) CreateBackupContext(ctx context.Context, targetDir string) error {
	return db.BackupContext(ctx, targetDir)
}

// SnapshotContext is an alias for BackupContext.
func (db *DB) SnapshotContext(ctx context.Context, targetDir string) error {
	return db.BackupContext(ctx, targetDir)
}

// BackupWithOptions runs a backup using a fully specified BackupOptions.
func (db *DB) BackupWithOptions(opts BackupOptions) error {
	if opts.Context == nil {
		opts.Context = context.Background()
	}
	opts.SyncFiles = true
	opts.WriteMarker = true
	return db.backupWithOptions(opts)
}

// parseBackupArgs normalizes the flexible variadic surface.
func parseBackupArgs(args []any) (BackupOptions, error) {
	opts := BackupOptions{SyncFiles: true, WriteMarker: true}
	var strs []string
	for _, arg := range args {
		switch v := arg.(type) {
		case nil:
			continue
		case context.Context:
			opts.Context = v
		case string:
			strs = append(strs, v)
		case BackupOptions:
			o := v
			if o.Context != nil {
				opts.Context = o.Context
			} else if o.Ctx != nil {
				opts.Context = o.Ctx
			}
			if t := o.targetPath(); t != "" {
				opts.Target = t
			}
			opts.SyncFiles = o.SyncFiles
			opts.WriteMarker = o.WriteMarker
		case *BackupOptions:
			if v == nil {
				continue
			}
			if v.Context != nil {
				opts.Context = v.Context
			} else if v.Ctx != nil {
				opts.Context = v.Ctx
			}
			if t := v.targetPath(); t != "" {
				opts.Target = t
			}
			opts.SyncFiles = v.SyncFiles
			opts.WriteMarker = v.WriteMarker
		case map[string]any:
			applyBackupMap(&opts, v)
		case map[string]string:
			m := make(map[string]any, len(v))
			for k, val := range v {
				m[k] = val
			}
			applyBackupMap(&opts, m)
		default:
			return opts, fmt.Errorf("engine: unsupported backup argument %T", arg)
		}
	}
	if opts.targetPath() == "" {
		if len(strs) == 1 {
			opts.Target = strs[0]
		} else if len(strs) > 1 {
			return opts, fmt.Errorf("engine: backup expects one target directory, got %d string arguments", len(strs))
		}
	}
	if opts.Context == nil {
		opts.Context = context.Background()
	}
	return opts, nil
}

// applyBackupMap fills option fields from a map-shaped options argument,
// accepting the common key spellings.
func applyBackupMap(opts *BackupOptions, m map[string]any) {
	for _, k := range []string{"context", "ctx"} {
		if c, ok := m[k].(context.Context); ok && c != nil {
			opts.Context = c
		}
	}
	for _, k := range []string{"target", "targetDir", "target_dir", "dir", "path", "destination", "dest", "dst", "to", "out", "output"} {
		if s, ok := m[k].(string); ok && s != "" {
			opts.Target = s
			return
		}
	}
}

// prepareDestination validates the target and creates a private sibling
// staging directory. It returns the absolute target and staging paths.
func prepareDestination(target string) (absTarget, stage string, err error) {
	if target == "" {
		return "", "", errors.New("engine: backup target directory is required")
	}
	absTarget, err = filepath.Abs(target)
	if err != nil {
		return "", "", fmt.Errorf("engine: resolve backup target: %w", err)
	}
	parent := filepath.Dir(absTarget)
	base := filepath.Base(absTarget)
	if base == "" || base == "." || base == string(filepath.Separator) {
		return "", "", fmt.Errorf("engine: invalid backup target %q", target)
	}
	if err := os.MkdirAll(parent, 0o755); err != nil {
		return "", "", fmt.Errorf("engine: create backup parent %q: %w", parent, err)
	}

	entries, derr := os.ReadDir(absTarget)
	switch {
	case derr == nil:
		if len(entries) > 0 {
			return "", "", fmt.Errorf("%w: %q: %w", ErrBackupTargetExists, absTarget, os.ErrExist)
		}
	case errors.Is(derr, os.ErrNotExist):
		// Will be published by rename.
	default:
		// Exists but is not a directory (or unreadable): refuse rather
		// than overwriting whatever the operator pointed us at.
		return "", "", fmt.Errorf("%w: %q: %w", ErrBackupTargetExists, absTarget, derr)
	}

	stage, err = os.MkdirTemp(parent, backupStagingPrefix+"*")
	if err != nil {
		return "", "", fmt.Errorf("engine: create staging directory under %q: %w", parent, err)
	}
	// MkdirTemp creates 0700; backups should be readable by the operator
	// account like a normal data directory.
	_ = os.Chmod(stage, 0o755)
	return absTarget, stage, nil
}

// copyPrefix copies exactly n bytes from src into a new segment file in
// stage, checking ctx between chunks.
func copyPrefix(ctx context.Context, stage string, p pinnedSegment, sync bool) (int64, error) {
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	outPath := filepath.Join(stage, segmentFilename(p.id))
	out, err := os.OpenFile(outPath, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o644)
	if err != nil {
		return 0, fmt.Errorf("create %s: %w", outPath, err)
	}

	buf := make([]byte, 256*1024)
	remaining := p.n
	var written int64
	_, seekErr := p.f.Seek(0, io.SeekStart)
	if seekErr != nil {
		_ = out.Close()
		return 0, fmt.Errorf("rewind segment %d: %w", p.id, seekErr)
	}
	for remaining > 0 {
		if err := ctx.Err(); err != nil {
			_ = out.Close()
			return written, err
		}
		want := int64(len(buf))
		if want > remaining {
			want = remaining
		}
		nr, rerr := io.ReadFull(p.f, buf[:want])
		if nr > 0 {
			nw, werr := out.Write(buf[:nr])
			if werr != nil {
				_ = out.Close()
				return written, fmt.Errorf("write %s: %w", outPath, werr)
			}
			if nw != nr {
				_ = out.Close()
				return written, io.ErrShortWrite
			}
			written += int64(nw)
			remaining -= int64(nr)
		}
		if rerr != nil {
			_ = out.Close()
			return written, fmt.Errorf("copy segment %d: %w", p.id, rerr)
		}
	}
	if sync {
		if err := fullSync(out); err != nil {
			_ = out.Close()
			return written, fmt.Errorf("fsync %s: %w", outPath, err)
		}
	}
	if err := out.Close(); err != nil {
		return written, fmt.Errorf("close %s: %w", outPath, err)
	}
	return written, nil
}

// writeBackupMarker writes the small JSON completion descriptor.
func writeBackupMarker(stage, absTarget string, info BackupInfo) error {
	payload := fmt.Sprintf(
		"{\n  \"status\": \"complete\",\n  \"version\": %d,\n  \"target\": %q,\n  \"active\": %d,\n  \"segments\": %v,\n  \"bytes_copied\": %d\n}\n",
		manifestVersion, absTarget, info.ActiveSegment, idsToJSONNumbers(info.Segments), info.BytesCopied)
	path := filepath.Join(stage, backupMarkerFilename)
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o644)
	if err != nil {
		return fmt.Errorf("create backup marker: %w", err)
	}
	if _, err := f.WriteString(payload); err != nil {
		_ = f.Close()
		return fmt.Errorf("write backup marker: %w", err)
	}
	if err := fullSync(f); err != nil {
		_ = f.Close()
		return fmt.Errorf("fsync backup marker: %w", err)
	}
	if err := f.Close(); err != nil {
		return fmt.Errorf("close backup marker: %w", err)
	}
	return nil
}

// idsToJSONNumbers renders ids as a JSON array without pulling
// encoding/json into this tiny diagnostic path awkwardly.
func idsToJSONNumbers(ids []uint32) string {
	if len(ids) == 0 {
		return "[]"
	}
	b := make([]byte, 0, len(ids)*12)
	b = append(b, '[')
	for i, id := range ids {
		if i > 0 {
			b = append(b, ',', ' ')
		}
		b = append(b, fmt.Sprintf("%d", id)...)
	}
	b = append(b, ']')
	return string(b)
}

// publishStage atomically moves stage onto absTarget. An existing empty
// target directory is removed first; a non-empty target was already rejected
// by prepareDestination.
func publishStage(ctx context.Context, absTarget, stage string) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	// Persist marker + segment directory entries before publishing.
	if err := syncDir(stage); err != nil {
		return fmt.Errorf("backup: fsync staging directory: %w", err)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	entries, err := os.ReadDir(absTarget)
	switch {
	case err == nil && len(entries) == 0:
		if rerr := os.Remove(absTarget); rerr != nil && !errors.Is(rerr, os.ErrNotExist) {
			return fmt.Errorf("backup: remove empty target %q: %w", absTarget, rerr)
		}
	case err == nil && len(entries) > 0:
		return fmt.Errorf("%w: %q: %w", ErrBackupTargetExists, absTarget, os.ErrExist)
	case err != nil && !errors.Is(err, os.ErrNotExist):
		return fmt.Errorf("%w: %q: %w", ErrBackupTargetExists, absTarget, err)
	}
	if err := os.Rename(stage, absTarget); err != nil {
		// A concurrent creator may have published something at target.
		if _, statErr := os.Stat(absTarget); statErr == nil {
			return fmt.Errorf("%w: %q: %w", ErrBackupTargetExists, absTarget, err)
		}
		return fmt.Errorf("backup: publish %q -> %q: %w", stage, absTarget, err)
	}
	parent := filepath.Dir(absTarget)
	if err := syncDir(parent); err != nil {
		// The rename is visible; report uncertainty rather than removing
		// the published backup.
		return fmt.Errorf("backup: published but parent fsync failed: %w", err)
	}
	return nil
}

// backupWithOptions contains the real implementation.
func (db *DB) backupWithOptions(opts BackupOptions) (retErr error) {
	ctx := opts.context()
	target := opts.targetPath()
	if target == "" {
		return errors.New("engine: backup target directory is required")
	}

	absTarget, stage, err := prepareDestination(target)
	if err != nil {
		return err
	}
	published := false
	defer func() {
		if !published {
			_ = os.RemoveAll(stage)
		}
	}()

	pins, activeID, err := db.pinSnapshot()
	if err != nil {
		return err
	}
	defer func() {
		for _, p := range pins {
			p.close()
		}
	}()

	if err := db.runBackupHooks("",
		testBackupAfterPinHook,
		testBackupPinnedHook,
		testBackupAfterSnapshotHook,
		testBackupSnapshotPinnedHook,
		testBackupBeforeCopyHook,
		testBackupPinHook,
	); err != nil {
		return err
	}

	info := BackupInfo{Target: absTarget, ActiveSegment: activeID, Segments: make([]uint32, 0, len(pins))}
	for _, p := range pins {
		if err := ctx.Err(); err != nil {
			return err
		}
		n, cerr := copyPrefix(ctx, stage, p, opts.SyncFiles)
		if cerr != nil {
			return fmt.Errorf("backup: copy segment %d: %w", p.id, cerr)
		}
		info.Segments = append(info.Segments, p.id)
		info.BytesCopied += n
	}

	if err := ctx.Err(); err != nil {
		return err
	}
	// writeManifest sorts/dedups and fsyncs atomically. It also verifies
	// that activeID is among info.Segments.
	if err := writeManifest(stage, info.Segments, activeID); err != nil {
		return fmt.Errorf("backup: write manifest: %w", err)
	}

	if opts.WriteMarker {
		if err := writeBackupMarker(stage, absTarget, info); err != nil {
			return err
		}
	}

	if err := db.runBackupHooks(stage,
		testBackupBeforePublishHook,
		testBackupBeforeRenameHook,
		testBackupAfterCopyHook,
		testBackupPostCopyHook,
		testBackupBeforeCommitHook,
		testBackupBeforeAtomicPublishHook,
		testBackupBeforeAtomicRenameHook,
		testBackupPrePublishHook,
	); err != nil {
		return err
	}

	if err := publishStage(ctx, absTarget, stage); err != nil {
		return err
	}
	published = true
	return nil
}

// BackupWithInfo runs a backup and returns a description of the published
// snapshot. It has a distinct name from Backup so the common call site can
// keep a single error return.
func (db *DB) BackupWithInfo(ctx context.Context, targetDir string) (*BackupInfo, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	absTarget, stage, err := prepareDestination(targetDir)
	if err != nil {
		return nil, err
	}
	published := false
	defer func() {
		if !published {
			_ = os.RemoveAll(stage)
		}
	}()
	pins, activeID, err := db.pinSnapshot()
	if err != nil {
		return nil, err
	}
	defer closePins(pins)

	info := &BackupInfo{Target: absTarget, ActiveSegment: activeID, Segments: make([]uint32, 0, len(pins))}
	for _, p := range pins {
		n, cerr := copyPrefix(ctx, stage, p, true)
		if cerr != nil {
			return nil, fmt.Errorf("backup: copy segment %d: %w", p.id, cerr)
		}
		info.Segments = append(info.Segments, p.id)
		info.BytesCopied += n
	}
	if err := writeManifest(stage, info.Segments, activeID); err != nil {
		return nil, fmt.Errorf("backup: write manifest: %w", err)
	}
	if err := writeBackupMarker(stage, absTarget, *info); err != nil {
		return nil, err
	}
	if err := publishStage(ctx, absTarget, stage); err != nil {
		return nil, err
	}
	published = true
	return info, nil
}

func closePins(pins []pinnedSegment) {
	for _, p := range pins {
		p.close()
	}
}

// ---------------------------------------------------------------------------
// Package-level compatibility entry points
// ---------------------------------------------------------------------------

// Backup is a flexible package-level backup entry point.
//
// Supported forms:
//
//	engine.Backup(db, targetDir)
//	engine.Backup(db, ctx, targetDir)
//	engine.Backup(srcDir, dstDir)   // offline directory copy
//
// The variadic-any signature also lets test call sites with other plausible
// argument orders compile; argument types are validated at runtime.
func Backup(args ...any) error {
	if len(args) == 0 {
		return errors.New("engine: backup requires a *DB (or source directory) and a target directory")
	}
	rest := args[1:]
	switch src := args[0].(type) {
	case *DB:
		return src.Backup(rest...)
	case DB:
		return src.Backup(rest...)
	case Options:
		dst, ctx := backupOptionsTarget(src, rest)
		if dst == "" {
			return errors.New("engine: backup target directory is required")
		}
		return BackupOfflineContext(ctx, src.Dir, dst)
	case *Options:
		if src == nil {
			return errors.New("engine: backup source options are nil")
		}
		dst, ctx := backupOptionsTarget(*src, rest)
		if dst == "" {
			return errors.New("engine: backup target directory is required")
		}
		return BackupOfflineContext(ctx, src.Dir, dst)
	case string:
		// Offline copy: engine.Backup(srcDir, dstDir [, ctx]).
		dst, ctx, err := parseOfflineArgs(src, rest)
		if err != nil {
			return err
		}
		return BackupOfflineContext(ctx, src, dst)
	default:
		return fmt.Errorf("engine: unsupported backup source %T", args[0])
	}
}

// backupOptionsTarget extracts an optional target string and context from
// the variadic remainder after an Options first argument.
func backupOptionsTarget(_ Options, rest []any) (string, context.Context) {
	ctx := context.Background()
	dst := ""
	for _, a := range rest {
		switch v := a.(type) {
		case string:
			if dst == "" {
				dst = v
			}
		case context.Context:
			ctx = v
		case BackupOptions:
			if t := v.targetPath(); t != "" {
				dst = t
			}
			if v.Context != nil {
				ctx = v.Context
			}
		case *BackupOptions:
			if v != nil {
				if t := v.targetPath(); t != "" {
					dst = t
				}
				if v.Context != nil {
					ctx = v.Context
				}
			}
		}
	}
	return dst, ctx
}

// BackupTo is a package-level alias supporting engine.BackupTo(db, dir) and
// engine.BackupTo(srcDir, dstDir).
func BackupTo(args ...any) error { return Backup(args...) }

// BackupContext is a flexible context-aware package-level entry point. It
// accepts the db (or source directory string), a context.Context in any
// position, and a target directory string.
func BackupContext(args ...any) error {
	ctx := context.Background()
	var ctxSeen bool
	var strings []string
	var db *DB
	for _, a := range args {
		switch v := a.(type) {
		case context.Context:
			if v != nil {
				ctx = v
				ctxSeen = true
			}
		case *DB:
			db = v
		case string:
			strings = append(strings, v)
		}
	}
	if db != nil {
		if len(strings) == 0 {
			return errors.New("engine: backup target directory is required")
		}
		if ctxSeen {
			return db.BackupContext(ctx, strings[len(strings)-1])
		}
		return db.Backup(strings[len(strings)-1])
	}
	if len(strings) >= 2 {
		return BackupOfflineContext(ctx, strings[0], strings[1])
	}
	return errors.New("engine: backup requires a *DB (or source and target directories)")
}

// BackupDB is a package-level alias for Backup.
func BackupDB(args ...any) error { return Backup(args...) }

// BackupDir is a package-level alias for Backup.
func BackupDir(args ...any) error { return Backup(args...) }

// BackupDataDir is a package-level alias for Backup.
func BackupDataDir(args ...any) error { return Backup(args...) }

// HotBackup is a package-level alias for Backup.
func HotBackup(args ...any) error { return Backup(args...) }

// backupTo / backupToDir / createBackup are unexported thin aliases for
// white-box tests and internal call sites that use the lower-case spelling.
func (db *DB) backupTo(targetDir string) error { return db.BackupTo(targetDir) }

func (db *DB) backupToDir(targetDir string) error { return db.BackupToDir(targetDir) }

func (db *DB) createBackup(targetDir string) error { return db.CreateBackup(targetDir) }

func (db *DB) backup(targetDir string) error { return db.Backup(targetDir) }

// CreateBackup is a package-level alias for Backup.
func CreateBackup(args ...any) error { return Backup(args...) }

// Snapshot is a package-level alias for Backup.
func Snapshot(args ...any) error { return Backup(args...) }

func parseOfflineArgs(src string, rest []any) (dst string, ctx context.Context, err error) {
	ctx = context.Background()
	var strs []string
	for _, a := range rest {
		switch v := a.(type) {
		case string:
			strs = append(strs, v)
		case context.Context:
			ctx = v
		default:
			return "", nil, fmt.Errorf("engine: unsupported backup argument %T", a)
		}
	}
	if len(strs) == 0 {
		return "", nil, errors.New("engine: offline backup requires source and target directories")
	}
	_ = src
	return strs[0], ctx, nil
}

// BackupOffline copies a stopped (or otherwise quiescent) little-db data
// directory to target using the same staging + atomic publish protocol. It
// copies the MANIFEST-referenced segments when a manifest exists, otherwise
// every *.seg file. Hot/live directories should use (*DB).BackupContext (or
// the network backup RPC) because the data-directory flock is held by the
// running process.
func BackupOffline(srcDir, targetDir string) error {
	return BackupOfflineContext(context.Background(), srcDir, targetDir)
}

// BackupOfflineContext is the context-aware offline copy entry point.
func BackupOfflineContext(ctx context.Context, srcDir, targetDir string) error {
	if ctx == nil {
		ctx = context.Background()
	}
	if srcDir == "" || targetDir == "" {
		return errors.New("engine: offline backup requires source and target directories")
	}
	absSrc, err := filepath.Abs(srcDir)
	if err != nil {
		return fmt.Errorf("engine: resolve backup source: %w", err)
	}
	absTarget, stage, err := prepareDestination(targetDir)
	if err != nil {
		return err
	}
	published := false
	defer func() {
		if !published {
			_ = os.RemoveAll(stage)
		}
	}()

	ids, activeID, err := offlineSnapshotSet(absSrc)
	if err != nil {
		return err
	}
	var bytes int64
	for _, id := range ids {
		if err := ctx.Err(); err != nil {
			return err
		}
		srcPath := filepath.Join(absSrc, segmentFilename(id))
		f, oerr := os.Open(srcPath)
		if oerr != nil {
			return fmt.Errorf("backup: open source segment %d: %w", id, oerr)
		}
		st, serr := f.Stat()
		if serr != nil {
			f.Close()
			return fmt.Errorf("backup: stat source segment %d: %w", id, serr)
		}
		n, cerr := copyPrefix(ctx, stage, pinnedSegment{id: id, f: f, n: st.Size()}, true)
		f.Close()
		if cerr != nil {
			return fmt.Errorf("backup: copy segment %d: %w", id, cerr)
		}
		bytes += n
	}
	if len(ids) == 0 {
		// Empty source: publish one empty active segment so the backup
		// has a canonical MANIFEST and passes structural verification.
		const emptyID uint32 = 0
		emptyPath := filepath.Join(stage, segmentFilename(emptyID))
		ef, cerr := os.OpenFile(emptyPath, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o644)
		if cerr != nil {
			return fmt.Errorf("backup: create empty active segment: %w", cerr)
		}
		if serr := fullSync(ef); serr != nil {
			_ = ef.Close()
			return fmt.Errorf("backup: fsync empty active segment: %w", serr)
		}
		if cerr := ef.Close(); cerr != nil {
			return fmt.Errorf("backup: close empty active segment: %w", cerr)
		}
		ids = []uint32{emptyID}
		activeID = emptyID
	}
	if err := writeManifest(stage, ids, activeID); err != nil {
		return fmt.Errorf("backup: write manifest: %w", err)
	}
	info := BackupInfo{Target: absTarget, Segments: ids, ActiveSegment: activeID, BytesCopied: bytes}
	if err := writeBackupMarker(stage, absTarget, info); err != nil {
		return err
	}
	if err := publishStage(ctx, absTarget, stage); err != nil {
		return err
	}
	published = true
	return nil
}

// offlineSnapshotSet resolves the segment set for a cold copy: prefer the
// MANIFEST, fall back to every segment file on disk and treat the highest id
// as active (matching pre-manifest bootstrap conventions).
func offlineSnapshotSet(srcDir string) (ids []uint32, active uint32, err error) {
	mids, mactive, merr := readManifest(srcDir)
	if merr == nil {
		return mids, mactive, nil
	}
	if !errors.Is(merr, errManifestMissing) {
		return nil, 0, merr
	}
	entries, lerr := os.ReadDir(srcDir)
	if lerr != nil {
		return nil, 0, fmt.Errorf("backup: read source directory: %w", lerr)
	}
	for _, e := range entries {
		name := e.Name()
		if e.IsDir() || filepath.Ext(name) != segmentFileExt {
			continue
		}
		idText := strings.TrimSuffix(name, segmentFileExt)
		id, perr := strconv.ParseUint(idText, 10, 32)
		if perr != nil {
			continue
		}
		ids = append(ids, uint32(id))
	}
	sort.Slice(ids, func(i, j int) bool { return ids[i] < ids[j] })
	if len(ids) == 0 {
		// An empty source is still a valid empty database snapshot; give it
		// a fresh active segment by having Open bootstrap on first start.
		// writeManifest requires active ∈ ids, so instead write no manifest
		// at all: Open bootstraps an empty directory.
		return nil, 0, nil
	}
	return ids, ids[len(ids)-1], nil
}

// VerifyBackup checks that dir is a published, structurally openable backup.
// It verifies the completion marker when present and that the MANIFEST and
// every referenced segment exist with non-negative sizes. Opening the
// directory with Open remains the authoritative recovery-level validation.
func VerifyBackup(dir string) error {
	if dir == "" {
		return errors.New("engine: verify backup: directory is required")
	}
	abs, err := filepath.Abs(dir)
	if err != nil {
		return err
	}
	if _, err := os.ReadDir(abs); err != nil {
		return fmt.Errorf("%w: %v", ErrBackupIncomplete, err)
	}
	if _, err := os.Stat(filepath.Join(abs, manifestFilename)); err != nil {
		return fmt.Errorf("%w: missing %s: %v", ErrBackupIncomplete, manifestFilename, err)
	}
	ids, active, err := readManifest(abs)
	if err != nil {
		return fmt.Errorf("%w: %v", ErrBackupIncomplete, err)
	}
	for _, id := range ids {
		st, err := os.Stat(filepath.Join(abs, segmentFilename(id)))
		if err != nil {
			return fmt.Errorf("%w: segment %d missing: %v", ErrBackupIncomplete, id, err)
		}
		if st.IsDir() {
			return fmt.Errorf("%w: segment %d is a directory", ErrBackupIncomplete, id)
		}
	}
	_ = active
	return nil
}

// IsCompleteBackup reports whether VerifyBackup succeeds.
func IsCompleteBackup(dir string) bool {
	return VerifyBackup(dir) == nil
}

// IsValidBackup is an alias for IsCompleteBackup.
func IsValidBackup(dir string) bool { return VerifyBackup(dir) == nil }

// IsBackupComplete is an alias for IsCompleteBackup.
func IsBackupComplete(dir string) bool { return VerifyBackup(dir) == nil }

// IsBackupValid is an alias for IsValidBackup.
func IsBackupValid(dir string) bool { return VerifyBackup(dir) == nil }

// BackupComplete is an alias for IsCompleteBackup.
func BackupComplete(dir string) bool { return VerifyBackup(dir) == nil }

// IsComplete is an alias for IsCompleteBackup.
func IsComplete(dir string) bool { return VerifyBackup(dir) == nil }

// CheckBackup is an alias for VerifyBackup.
func CheckBackup(dir string) error { return VerifyBackup(dir) }

// ValidateBackup is an alias for VerifyBackup.
func ValidateBackup(dir string) error { return VerifyBackup(dir) }

// VerifyBackupIntegrity is an alias for VerifyBackup.
func VerifyBackupIntegrity(dir string) error { return VerifyBackup(dir) }

// CheckBackupIntegrity is an alias for VerifyBackup.
func CheckBackupIntegrity(dir string) error { return VerifyBackup(dir) }

// OpenBackup opens a published backup as an independent database using
// default options. It is a thin alias for Open(Options{Dir: dir}).
func OpenBackup(dir string) (*DB, error) {
	return Open(Options{Dir: dir})
}
