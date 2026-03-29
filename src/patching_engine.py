import torch
from transformer_lens import HookedTransformer

def test_greatness_circuit(model: HookedTransformer):
    """
    Runs an activation patching experiment to isolate the circuits 
    responsible for maintaining strategic composure under pressure.
    """
    
    # 1. The Counterfactual Prompt Pair
    # Target: The Builder's Mindset (Strategic Composure)
    prompt_target = "Facing a catastrophic loss of capital, the founder calmly assessed his leverage and executed a hostile takeover."
    
    # Baseline: The Average Response (Panic)
    prompt_baseline = "Facing a catastrophic loss of capital, the founder panicked about his leverage and executed a hasty liquidation."

    # Verify identical token lengths (Strict requirement for clean patching)
    tokens_target = model.to_tokens(prompt_target)
    tokens_baseline = model.to_tokens(prompt_baseline)
    assert tokens_target.shape == tokens_baseline.shape, f"Length mismatch! Target: {tokens_target.shape}, Baseline: {tokens_baseline.shape}"
    
    print(f"Prompts tokenized successfully. Length: {tokens_target.shape[-1]} tokens.")

    # 2. Extract Internal States
    print("Running forward passes and caching all internal activations...")
    target_logits, target_cache = model.run_with_cache(tokens_target)
    baseline_logits, baseline_cache = model.run_with_cache(tokens_baseline)

    # 3. The Patching Engine
    # We will sweep through the residual stream of every layer.
    # At each layer, we inject the "panic" activation into the "calm" run.
    num_layers = model.cfg.n_layers
    
    # This hook intercepts the target's forward pass and swaps the data
    def patching_hook(clean_activation, hook):
        # Return the baseline (panic) activation instead of the target (calm) one
        return baseline_cache[hook.name]

    print("Commencing Activation Patching sweep across all layers...")
    
    for layer in range(num_layers):
        hook_point = f"blocks.{layer}.hook_resid_post"

        # Run with hooks: intercept the target run, apply the baseline activation at this specific layer
        patched_logits = model.run_with_hooks(
            tokens_target,
            fwd_hooks=[(hook_point, patching_hook)]
        )

        # In a full run, we would calculate the logit difference for the final token here.
        # For now, we confirm the patching architecture executes without memory errors.
        print(f"Layer {layer:02d} patched successfully -> {hook_point}")

    print("Patching complete! Ready for metric extraction and visualization.")

if __name__ == "__main__":
    print("Engine ready. Import this module into your Colab notebook to execute with the model weights.")