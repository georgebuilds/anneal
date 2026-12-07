package main

import (
	"flag"
	"fmt"
	"os"
	"strconv"
	"strings"
)

// parsedFlags holds the values of the global flags.
type parsedFlags struct {
	device string
	debug  int
	viz    bool
}

// splitFlagsAndPositional separates flag tokens (and space-separated flag
// arguments for non-boolean flags registered on fs) from positional tokens so
// flags may appear either before or after positional arguments.
func splitFlagsAndPositional(fs *flag.FlagSet, args []string) ([]string, []string) {
	flagArgs := make([]string, 0, len(args))
	posArgs := make([]string, 0, len(args))
	for i := 0; i < len(args); i++ {
		a := args[i]
		if a == "--" {
			posArgs = append(posArgs, args[i+1:]...)
			break
		}
		if len(a) > 1 && a[0] == '-' {
			flagArgs = append(flagArgs, a)
			name := strings.TrimLeft(a, "-")
			if name != "" && !strings.Contains(name, "=") {
				if f := fs.Lookup(name); f != nil {
					isBool := false
					if bf, ok := f.Value.(interface{ IsBoolFlag() bool }); ok && bf.IsBoolFlag() {
						isBool = true
					}
					if !isBool && i+1 < len(args) {
						i++
						flagArgs = append(flagArgs, args[i])
					}
				}
			}
			continue
		}
		posArgs = append(posArgs, a)
	}
	return flagArgs, posArgs
}

// parseFlags adds --device, --debug, --viz to a FlagSet named `name`, parses
// args, then applies VIZ=1 and DEBUG=N env aliases for any flag not explicitly
// set via the command line. Explicit flags always win over env aliases.
//
// Returns the parsed flags, the remaining positional args, and any error.
func parseFlags(name string, args []string) (*parsedFlags, []string, error) {
	fs := flag.NewFlagSet(name, flag.ContinueOnError)

	device := fs.String("device", "webgpu", "target device")
	debug := fs.Int("debug", 0, "debug verbosity level (0-3)")
	viz := fs.Bool("viz", false, "enable graph visualization")

	flagArgs, posArgs := splitFlagsAndPositional(fs, args)
	if err := fs.Parse(flagArgs); err != nil {
		return nil, nil, fmt.Errorf("flag parse: %w", err)
	}
	posArgs = append(posArgs, fs.Args()...)

	// Detect which flags were explicitly set on the command line.
	explicitlySet := map[string]bool{}
	fs.Visit(func(f *flag.Flag) {
		explicitlySet[f.Name] = true
	})

	// Apply env aliases only when the corresponding flag was not explicitly set.
	if !explicitlySet["viz"] {
		if v := os.Getenv("VIZ"); v == "1" {
			*viz = true
		}
	}
	if !explicitlySet["debug"] {
		if v := os.Getenv("DEBUG"); v != "" {
			n, err := strconv.Atoi(v)
			if err == nil {
				*debug = n
			}
		}
	}

	return &parsedFlags{
		device: *device,
		debug:  *debug,
		viz:    *viz,
	}, posArgs, nil
}
