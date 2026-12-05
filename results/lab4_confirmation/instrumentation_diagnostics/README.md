# Excluded checker setup attempts

The first real-text probe completed CPU inference, but its observer hooked
`llama_sampler_sample`, which the supplied CLI sampling path does not call.
The capture was therefore unavailable and was not accepted as a numerical
diagnostic. The corrected observer records the first logits getter and the
outer sampler-chain selection. `initial_sampler_hook/` retains the probe output.

The first mixed CLI invocation used the benchmark's slash-separated device
syntax. The CLI requires comma-separated devices and tensor-split proportions;
it rejected the argument before inference. That failed raw record remains in
the journal and `cli_device_syntax/` retains its output. After correction,
all fifteen intended prompt/backend captures completed. The corrected observer
and deployed library hashes are retained with the measurement packet.
