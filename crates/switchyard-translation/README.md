# switchyard-translation

Pure Rust translation between OpenAI Chat Completions, OpenAI Responses, and Anthropic Messages
request, response, and streaming formats.

The crate translates through provider-neutral LLM types from `switchyard-protocol` and does not
depend on provider SDKs, HTTP servers, Python, or FFI bindings.

This is a translation tool, not a validation tool. It assumes each request or response conforms to its source API’s schema. Unless explicitly documented, the library makes no guarantees about how malformed payloads are handled.

## Translate a request

```rust
use serde_json::json;
use switchyard_translation::{TranslationEngine, TranslationPolicy, WireFormat};

fn translate_request() -> Result<(), Box<dyn std::error::Error>> {
    let request = json!({
        "model": "switchyard",
        "input": "What's the weather in Paris?",
        "tools": [{
            "type": "function",
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": { "type": "string" }
                }
            }
        }]
    });

    let engine = TranslationEngine::default();

    for destination in [WireFormat::OpenAiChat, WireFormat::AnthropicMessages] {
        let policy = TranslationPolicy::for_target(destination);
        let result = engine.translate_request(
            WireFormat::OpenAiResponses,
            destination,
            &request,
            &policy,
        )?;
        println!(
            "Responses -> {}\n{}\nDiagnostics: {}\n",
            destination.as_str(),
            serde_json::to_string_pretty(&result.body)?,
            serde_json::to_string_pretty(&result.diagnostics)?
        );
    }

    Ok(())
}
```

## Translate a response

```rust
use serde_json::json;
use switchyard_translation::{TranslationEngine, TranslationPolicy, WireFormat};

fn translate_response() -> Result<(), Box<dyn std::error::Error>> {
    let response = json!({
        "output": [{
            "type": "function_call",
            "call_id": "call_weather",
            "name": "get_weather",
            "arguments": "{\"city\":\"Paris\"}"
        }]
    });

    let engine = TranslationEngine::default();

    for destination in [WireFormat::OpenAiChat, WireFormat::AnthropicMessages] {
        let policy = TranslationPolicy::for_target(destination);
        let result = engine.translate_response(
            WireFormat::OpenAiResponses,
            destination,
            &response,
            &policy,
        )?;
        println!(
            "Responses -> {}\n{}\nDiagnostics: {}\n",
            destination.as_str(),
            serde_json::to_string_pretty(&result.body)?,
            serde_json::to_string_pretty(&result.diagnostics)?
        );
    }

    Ok(())
}
```

To restore Responses tool namespaces and custom tool calls, use
`translate_response_with_extensions(source, target, body, request_extensions, policy)`.
Pass `&decoded_request.request.extensions` from the original request returned by
`decode_request`. Empty extensions preserve the behavior of `translate_response`.
Extensions apply after encoding, including when a same-format response is preserved.

## Translation policy

The examples above use `TranslationPolicy::for_target(target)` to set capabilities for the
destination wire format. A translation policy also controls how the codec handles information
loss, missing IDs, and source payloads.

The default policy:

- Allows known information loss with warnings.
- Generates stable IDs when the source has none.
- Keeps the source payload in memory.

`TranslationPolicy::default()` leaves target capabilities unspecified. Use it when decoding
without a destination or when supplying your own capability constraints.

The `lossy_conversion_policy` field controls whether known conversions that lose
information are allowed. `LossyConversionPolicy` has two variants:

- `AllowWithDiagnostics` (default): continue translation and record a
  `lossy_conversion` warning in the result's `diagnostics` field.
- `Reject`: return `TranslationError::LossyConversion` when a known lossy conversion
  is encountered.

Calling `translate_request`/`translate_response` annotates every diagnostic with
source and target formats.

To reject known lossy conversions:

```rust
use switchyard_translation::{LossyConversionPolicy, TranslationPolicy};

let policy = TranslationPolicy {
    lossy_conversion_policy: LossyConversionPolicy::Reject,
    ..TranslationPolicy::default()
};
```

## License

Licensed under the Apache License, Version 2.0. See the
[Switchyard repository](https://github.com/NVIDIA-NeMo/Switchyard) for details.
