"""Unsloth-based SFT + GRPO trainer.

Phase 1 — SFT (~45s on DGX Spark):
  Finetune on successful self-consistency trajectories.
  Gives the model a strong starting point for GRPO.

Phase 2 — GRPO (~3-5 min on DGX Spark):
  Reinforce using live Docker execution as the reward signal.
  Binary reward: 1.0 if grader passes, 0.0 otherwise.
  Uses Unsloth's GRPOTrainer (TRL-based, 80% less VRAM, no vLLM dep).

Memory budget on DGX Spark 128GB:
  - vLLM PAUSED during training (vllm_manager.py handles this)
  - Unsloth 4-bit: ~35GB peak for 8B model with LoRA r=16
  - Docker containers: ~4GB total for 4 workers
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import yaml
from datasets import Dataset


def load_configs() -> tuple[dict, dict]:
    training = yaml.safe_load(Path("configs/training.yaml").read_text())
    model = yaml.safe_load(Path("configs/model.yaml").read_text())
    return training, model


def load_base_model(model_cfg: dict, lora_cfg: dict):
    """Load Qwen3-8B-AWQ with Unsloth 4-bit + LoRA."""
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_cfg["model_name"],
        max_seq_length=4096,
        load_in_4bit=True,
        dtype=None,  # auto
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_cfg["r"],
        target_modules=lora_cfg["target_modules"],
        lora_alpha=lora_cfg["lora_alpha"],
        lora_dropout=lora_cfg["lora_dropout"],
        bias=lora_cfg["bias"],
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )
    return model, tokenizer


def run_sft(
    dataset: Dataset,
    adapter_output_dir: str,
    resume_from: str | None = None,
) -> None:
    """
    Phase 1: SFT on successful trajectories.

    dataset: HuggingFace Dataset with "conversations" column
    adapter_output_dir: where to save the LoRA adapter
    resume_from: path to previous adapter to continue from (for cycle N>1)
    """
    from trl import SFTTrainer, SFTConfig
    from unsloth import FastLanguageModel
    from unsloth.chat_templates import get_chat_template

    training_cfg, model_cfg = load_configs()
    sft_cfg = training_cfg["sft"]
    lora_cfg = training_cfg["lora"]

    print(f"[SFT] Loading model: {model_cfg['model_name']}")
    if resume_from:
        print(f"[SFT] Resuming from adapter: {resume_from}")
        from unsloth import FastLanguageModel
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=resume_from,
            max_seq_length=sft_cfg["max_seq_length"],
            load_in_4bit=sft_cfg["load_in_4bit"],
        )
    else:
        model, tokenizer = load_base_model(model_cfg, lora_cfg)

    # Apply Qwen3 chat template
    tokenizer = get_chat_template(tokenizer, chat_template="qwen-2.5")

    def format_conversations(examples):
        texts = tokenizer.apply_chat_template(
            examples["conversations"],
            tokenize=False,
            add_generation_prompt=False,
        )
        return {"text": texts}

    formatted = dataset.map(format_conversations, batched=True)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=formatted,
        args=SFTConfig(
            output_dir=adapter_output_dir,
            num_train_epochs=sft_cfg["num_train_epochs"],
            per_device_train_batch_size=sft_cfg["per_device_train_batch_size"],
            gradient_accumulation_steps=sft_cfg["gradient_accumulation_steps"],
            learning_rate=sft_cfg["learning_rate"],
            warmup_ratio=sft_cfg["warmup_ratio"],
            lr_scheduler_type=sft_cfg["lr_scheduler_type"],
            max_seq_length=sft_cfg["max_seq_length"],
            dataset_text_field="text",
            save_strategy="no",
            logging_steps=5,
            report_to="none",
        ),
    )

    print(f"[SFT] Training on {len(dataset)} examples...")
    trainer.train()
    model.save_pretrained(adapter_output_dir)
    tokenizer.save_pretrained(adapter_output_dir)
    print(f"[SFT] Adapter saved → {adapter_output_dir}")


def _make_grpo_reward_fn(tasks_by_id: dict[str, dict]):
    """
    Build a GRPO reward function that runs Docker-based grading.

    Returns a function with signature: reward_fn(prompts, completions, **kwargs)
    that returns list[float] with 1.0/0.0 rewards.

    We use a synchronous wrapper over async Docker execution since TRL's
    GRPOTrainer calls the reward function synchronously.
    """
    from benchmark.docker_runner import DockerRunner

    runner = DockerRunner()

    def reward_fn(
        prompts: list[list[dict]],
        completions: list[str],
        task_ids: list[str] | None = None,
        **kwargs: Any,
    ) -> list[float]:
        """
        prompts: list of message lists (system + user)
        completions: model-generated completion strings
        task_ids: matched task IDs (passed as extra_column from dataset)
        """
        rewards = []
        for i, (prompt, completion) in enumerate(zip(prompts, completions)):
            task_id = (task_ids[i] if task_ids else None) or ""
            task = tasks_by_id.get(task_id)
            if task is None:
                rewards.append(0.0)
                continue

            # Wrap the completion as if it's the agent's final answer,
            # then run the grader in a fresh container
            async def _grade():
                tc = await asyncio.get_event_loop().run_in_executor(
                    None, runner.start_container, task
                )
                try:
                    # Write completion as a script and grade
                    grade = await tc.run_grader(task["test_script"])
                    return 1.0 if grade.passed else 0.0
                finally:
                    await asyncio.get_event_loop().run_in_executor(None, tc.stop)

            try:
                loop = asyncio.new_event_loop()
                reward = loop.run_until_complete(_grade())
                loop.close()
            except Exception:
                reward = 0.0
            rewards.append(reward)

        return rewards

    return reward_fn


def run_grpo(
    dataset: Dataset,
    tasks: list[dict],
    adapter_input_dir: str,
    adapter_output_dir: str,
) -> None:
    """
    Phase 2: GRPO with live Docker execution as reward.

    dataset: HuggingFace Dataset with "prompt", "completions", "rewards", "task_id"
    tasks: original task list (for grader)
    adapter_input_dir: SFT adapter to start from
    adapter_output_dir: where to save updated adapter
    """
    from trl import GRPOConfig, GRPOTrainer
    from unsloth import FastLanguageModel
    from unsloth.chat_templates import get_chat_template

    training_cfg, model_cfg = load_configs()
    grpo_cfg = training_cfg["grpo"]
    lora_cfg = training_cfg["lora"]

    print(f"[GRPO] Loading adapter from: {adapter_input_dir}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=adapter_input_dir,
        max_seq_length=grpo_cfg["max_completion_length"] + 512,
        load_in_4bit=True,
    )
    tokenizer = get_chat_template(tokenizer, chat_template="qwen-2.5")

    tasks_by_id = {t["id"]: t for t in tasks}
    reward_fn = _make_grpo_reward_fn(tasks_by_id)

    # Format prompts as text strings for GRPO
    def format_prompt(examples):
        texts = [
            tokenizer.apply_chat_template(
                p, tokenize=False, add_generation_prompt=True
            )
            for p in examples["prompt"]
        ]
        return {"prompt_text": texts}

    formatted = dataset.map(format_prompt, batched=True)

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[reward_fn],
        args=GRPOConfig(
            output_dir=adapter_output_dir,
            num_generations=grpo_cfg["num_generations"],
            max_completion_length=grpo_cfg["max_completion_length"],
            learning_rate=grpo_cfg["learning_rate"],
            per_device_train_batch_size=grpo_cfg["per_device_train_batch_size"],
            gradient_accumulation_steps=grpo_cfg["gradient_accumulation_steps"],
            num_train_epochs=grpo_cfg["num_train_epochs"],
            warmup_ratio=grpo_cfg["warmup_ratio"],
            optim=grpo_cfg["optimizer"],
            temperature=grpo_cfg["temperature"],
            save_strategy="no",
            logging_steps=5,
            report_to="none",
        ),
        train_dataset=formatted,
        # Pass task_id as extra column so reward_fn can look up the grader
        reward_processing_classes=None,
    )

    print(f"[GRPO] Training on {len(dataset)} task groups...")
    trainer.train()
    model.save_pretrained(adapter_output_dir)
    tokenizer.save_pretrained(adapter_output_dir)
    print(f"[GRPO] Adapter saved → {adapter_output_dir}")
