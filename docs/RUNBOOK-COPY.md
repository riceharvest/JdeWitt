# Runbook: a copy must not be able to write master

Read this before your first `git` command in any copy of this repository. Three
independent children broke this rule on 2026-11-30 and each one wrote into master's
git directory from a directory they believed was their own.

## Before your first git command

1. **Do not `cp -r` a checkout that contains `.git`.** Build the copy without it:
   `git -C <repo> archive HEAD | tar -x -C <copy>`, or `git clone --no-hardlinks <repo> <copy>`.
   If you already `cp -r`'d, run `rm -rf <copy>/.git` **before any git command in it**.
2. **Prove the copy is the copy, or prove it has no repo at all.** In the copy,
   `git rev-parse --absolute-git-dir` must print `<copy>/.git` and nothing else. A path
   outside the copy means the copy is an alias of the real store and every commit you make
   lands on master. If it instead fails with `not a git repository`, that is the state you
   want — it is what `git archive | tar -x` and `rm -rf <copy>/.git` give you. Deleting
   `.git` is not sufficient on its own: a copy placed *inside* another checkout makes git
   walk up and find that repository, which is the same hazard one directory up.
3. **Treat a second worktree as the same hazard.** A worktree carries a `.git` *file*
   with `gitdir: .../.git/worktrees/<name>`; two worktrees share one ref store, so a
   stray `git -C <a-different-worktree>` reads and writes the same `refs/heads/*`.
4. **Writes are banned in a copy, full stop** — `add`, `commit`, `stash`, `reset`,
   `update-ref`, `checkout -b`. Read-only git (`log`, `show`, `rev-parse`) is fine *after*
   step 2. `fsck --lost-found` is not in that list: it writes into the git dir it is
   pointed at, so it belongs to the incident owner, not to you.
5. **If you do not need git in the copy, delete it.** `rm -rf <copy>/.git` is the safest
   single command available to you here.

## Why it happens in this repository

`/mnt/ssd/dev workspace/jdewitt-master/.git` is not a directory. It is one line:

    gitdir: /mnt/ssd/dev workspace/JdeWitt/.git/worktrees/jdewitt-master

That is master's worktree pointer into `/mnt/ssd/dev workspace/JdeWitt/.git`. A `cp -r`
of this checkout copies that line verbatim; from then on `git` in the "copy" resolves
master's object store, master's refs and master's index. Nothing announces it.

## What it cost, three times

- A child `cp -r`'d the checkout into scratch and committed. `refs/heads/master` walked
  `2b5236b → 4b4b8ea` (`baseline snapshot of the working tree`) `→ 3f38cf7`
  (`wip: projection modes`). It was put back with `git update-ref refs/heads/master
  2b5236b`; `git reflog show refs/heads/master` still shows both of those commits.
- A child ran `git add -N` in a copy and left master's **index** stale.
- A child left master's index dirty, so the next person's `git status` in the real tree
  listed files nobody in that session had touched.

## After a suspected incident

Run these in the real repo, in this order. The refs first, the tree last.

    git -C <repo> rev-parse HEAD
    git -C <repo> reflog --all | grep -v 'reset: moving'
    git -C <repo> fsck --lost-found

Name the commit in the reflog that should not be on master. Only then restore the ref
(`git update-ref refs/heads/master <snapshot>`), and only if the chain is wrong.

**Then verify the tree by CONTENT, not by `git diff`.** Snapshot the commit you are
comparing against, walk every path it holds, and recompute the sha256 of each file in the
worktree. `git diff` is useless here precisely because the index is the thing that got
corrupted: a stale index reports phantom deletions for files that are present and
identical, and it will report a clean tree while real edits sit unstaged.

The recovery this repository actually used was
`git update-ref refs/heads/master 2b5236bd5158fab3499e204bbbc33f01366a8b67` after the ref
had moved. The content audit that followed found **0 missing files and 9 files differing
— all nine this run's own edits**. Both figures are that audit's numbers at recovery
time; the tree has been edited since, so re-running the audit today measures today.

## The stale-index corollary, measured this run

`git ls-files -s <new-file>` printing **nothing** while `git status` shows `?? <new-file>`
means the file is untracked in a stale index — **not** that the file is missing. Read what
a refresh would do before you do it:

    git -C <repo> add -A --dry-run

That list is the diff between the index and the tree. If it names files you did not
touch, you are in someone else's index and the answer is to stop, not to `add`.

## One screen

    cp -r containing .git   ->  never; git archive | tar -x, or rm -rf <copy>/.git first
    git in a copy           ->  only after rev-parse --absolute-git-dir stays inside it
    worktree siblings       ->  one ref store; a stray -C writes master
    after an incident       ->  reflog -> fsck -> update-ref -> sha256 audit (not git diff)
    empty ls-files + "??"   ->  stale index; check `add -A --dry-run`
