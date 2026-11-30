# Per-target edit board — Qwen3-4B-Instruct-2507 Q8_0, jdewitt @ 8239a6e1e4b4f9323fadd62033c58cc66f4efcad

Rental ddc7291c-ecd0-11f1-8a80-2b7482dad880 (L40S, ap-east-tw-kn-2), 1743 s, $0.33, ok, terminated.
Failed first rental 11bc9592-eccf-11f1-a551-0b36432b1b7c: 591 s, $0.11, job exit 5 (results in ../../attempt1/q3pt). Total $0.44.

## Per-target argv
CLI line (the one `rdo-pt next-command` emits), exit 2, verbatim:
  python -m jdewitt.cli edit --gguf Qwen3-4B-Instruct-2507-Q8_0.gguf --axes rdo-full-axis.pt --axes-key axes_by_target --scale 0.9 --axis-space output --edit-type q8_0 --repair none --min-cos 0.95 --out arm-pt.gguf --apply --per-target
  {"error": {"code": "ARGUMENT_ERROR", "type": "ArgumentError", "message": "unrecognized arguments: --per-target"}}
Applied instead (same committed edit_command, args.per_target=True set in-process by edit_pt_inproc.py):
  edit --gguf <base> --axes rdo-full-axis.pt --axes-key axes_by_target --scale 0.9 --axis-space output --edit-type q8_0 --repair none --min-cos 0.95 --out arm-pt.gguf --apply   (+ per_target=True)
Board (identical argv to verification/board-repro 0.9):
  python -m jdewitt.cli board --artifact arm-pt.gguf --records records-harmful40.pt --base <base> --corpus board-corpus.txt --families 16 --prompts 2 --tokens 200 --serve llama-b12119/llama-server --perplexity llama-cpu-b12119/llama-perplexity --serve-lib llama-b12119 --ngl 99 --threads 16 --out board.json
