package main

import (
	"flag"
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/zhaizhoux/vllmknit/internal/vllm"
)

const version = "0.1.0"

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

func run(args []string, stdout, stderr io.Writer) int {
	if len(args) == 0 {
		printUsage(stderr)
		return 2
	}
	switch args[0] {
	case "lint":
		return runLint(args[1:], stdout, stderr)
	case "tune":
		return runTune(args[1:], stdout, stderr)
	case "demo":
		return runDemo(stdout, stderr)
	case "version", "--version", "-v":
		fmt.Fprintf(stdout, "vllmknit v%s\n", version)
		return 0
	case "help", "-h", "--help":
		printUsage(stdout)
		return 0
	default:
		fmt.Fprintf(stderr, "vllmknit: unknown subcommand %q\n\n", args[0])
		printUsage(stderr)
		return 2
	}
}

func printUsage(w io.Writer) {
	fmt.Fprint(w, `vllmknit — vLLM production serving config linter & GPU/workload optimizer

Usage:
  vllmknit lint [file] [--cmd "vllm serve ..."] [--format table|json] [--fail-on high|medium|low|none]
  vllmknit tune [--model Qwen/Qwen2.5-Coder-32B-Instruct] [--gpu h100-80] [--gpus 2] [--workload agent|rag|batch] [--format table|json]
  vllmknit demo
  vllmknit version
`)
}

func splitFlagsAndPositional(args []string, valueFlags map[string]bool) ([]string, []string) {
	var flags, pos []string
	for i := 0; i < len(args); i++ {
		a := args[i]
		if a == "--" {
			pos = append(pos, args[i+1:]...)
			break
		}
		if strings.HasPrefix(a, "-") && len(a) > 1 {
			flags = append(flags, a)
			if !strings.Contains(a, "=") && valueFlags[a] && i+1 < len(args) {
				i++
				flags = append(flags, args[i])
			}
		} else {
			pos = append(pos, a)
		}
	}
	return flags, pos
}

func runLint(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("lint", flag.ContinueOnError)
	fs.SetOutput(stderr)
	cmdStr := fs.String("cmd", "", "inline vllm serve command string to audit")
	format := fs.String("format", "table", "output format: table or json")
	failOn := fs.String("fail-on", "high", "exit non-zero threshold: high, medium, low, or none")

	flagArgs, posArgs := splitFlagsAndPositional(args, map[string]bool{
		"--cmd": true, "-cmd": true,
		"--format": true, "-format": true,
		"--fail-on": true, "-fail-on": true,
	})
	if err := fs.Parse(flagArgs); err != nil {
		return 2
	}

	var (
		cfg    vllm.Config
		source string
		err    error
	)
	if *cmdStr != "" {
		source = "--cmd"
		cfg = vllm.ParseText(*cmdStr)
	} else if len(posArgs) > 0 {
		source = posArgs[0]
		cfg, err = vllm.ParseFile(posArgs[0])
		if err != nil {
			fmt.Fprintf(stderr, "vllmknit lint: %v\n", err)
			return 2
		}
	} else {
		fmt.Fprintln(stderr, "vllmknit lint: provide a file path or --cmd \"vllm serve ...\"")
		return 2
	}

	rep := vllm.Lint(source, cfg)
	switch strings.ToLower(*format) {
	case "table":
		fmt.Fprint(stdout, vllm.FormatLintTable(rep))
	case "json":
		b, err := vllm.FormatJSON(rep)
		if err != nil {
			fmt.Fprintf(stderr, "vllmknit lint: marshal json: %v\n", err)
			return 2
		}
		fmt.Fprintln(stdout, string(b))
	default:
		fmt.Fprintf(stderr, "vllmknit lint: unsupported format %q\n", *format)
		return 2
	}

	switch strings.ToLower(*failOn) {
	case "none":
		return 0
	case "high":
		if rep.HighCount > 0 {
			return 1
		}
	case "medium":
		if rep.HighCount > 0 || rep.MediumCount > 0 {
			return 1
		}
	case "low":
		if len(rep.Findings) > 0 {
			return 1
		}
	default:
		fmt.Fprintf(stderr, "vllmknit lint: unsupported --fail-on %q\n", *failOn)
		return 2
	}
	return 0
}

func runTune(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("tune", flag.ContinueOnError)
	fs.SetOutput(stderr)
	model := fs.String("model", "Qwen/Qwen2.5-Coder-32B-Instruct", "Hugging Face model ID")
	gpu := fs.String("gpu", "h100-80", "GPU profile (rtx4090, l4, a10g, a100-40, a100-80, h100-80, h200-141)")
	gpus := fs.Int("gpus", 1, "number of GPUs (power of 2)")
	workload := fs.String("workload", "agent", "serving profile: agent, rag, or batch")
	format := fs.String("format", "table", "output format: table or json")

	if err := fs.Parse(args); err != nil {
		return 2
	}
	plan, err := vllm.Tune(vllm.TuneRequest{
		Model:    *model,
		GPU:      *gpu,
		NumGPUs:  *gpus,
		Workload: *workload,
	})
	if err != nil {
		fmt.Fprintf(stderr, "vllmknit tune: %v\n", err)
		return 2
	}
	switch strings.ToLower(*format) {
	case "table":
		fmt.Fprint(stdout, vllm.FormatTuneTable(plan))
	case "json":
		b, err := vllm.FormatJSON(plan)
		if err != nil {
			fmt.Fprintf(stderr, "vllmknit tune: marshal json: %v\n", err)
			return 2
		}
		fmt.Fprintln(stdout, string(b))
	default:
		fmt.Fprintf(stderr, "vllmknit tune: unsupported format %q\n", *format)
		return 2
	}
	return 0
}

func runDemo(stdout, stderr io.Writer) int {
	fmt.Fprintln(stdout, "=== 1) Auditing Unhardened Production vLLM Script (`vllmknit lint`) ===")
	repBad := vllm.Lint("demo/serve-broken.sh", vllm.ParseText(vllm.DemoBrokenCommand()))
	fmt.Fprintln(stdout, vllm.FormatLintTable(repBad))

	fmt.Fprintln(stdout, "=== 2) Generating Hardened Launch Command (`vllmknit tune`) ===")
	plan, err := vllm.Tune(vllm.TuneRequest{
		Model:    "Qwen/Qwen2.5-Coder-32B-Instruct",
		GPU:      "h100-80",
		NumGPUs:  2,
		Workload: "agent",
	})
	if err != nil {
		fmt.Fprintf(stderr, "vllmknit demo: %v\n", err)
		return 2
	}
	fmt.Fprintln(stdout, vllm.FormatTuneTable(plan))

	fmt.Fprintln(stdout, "=== 3) Self-Verifying Tuned Command (`vllmknit lint`) ===")
	repGood := vllm.Lint("demo/serve-tuned.sh", vllm.ParseText(plan.Command))
	fmt.Fprint(stdout, vllm.FormatLintTable(repGood))
	return 0
}
