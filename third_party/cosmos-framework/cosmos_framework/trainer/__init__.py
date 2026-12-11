# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import functools
import inspect
import os
import signal

import torch
import torch.distributed as dist
import torch.utils.data

from cosmos_framework.utils.flags import INTERNAL
from cosmos_framework.utils.context_managers import distributed_init
from cosmos_framework.utils.profiling import maybe_enable_memory_snapshot, maybe_enable_nsys_profiling, maybe_enable_profiling

try:
    from megatron.core import parallel_state

    USE_MEGATRON = True
except ImportError:
    USE_MEGATRON = False


from cosmos_framework.utils.lazy_config import LazyConfig, instantiate
from cosmos_framework.model._base import ImaginaireModel
from cosmos_framework.trainer.training_mode import (
    restore_training_modes,
    select_batch_owner_rank,
    snapshot_training_modes,
    use_ema_for_validation,
)
from cosmos_framework.utils import callback, distributed, ema, log, misc
from cosmos_framework.utils.checkpointer import Checkpointer
from cosmos_framework.utils.generator import rand_state
from cosmos_framework.utils.misc import StragglerDetectorV2



class ImaginaireTrainer:
    """The base trainer class of Imaginaire.

    All trainers in Imaginaire should inherit ImaginaireTrainer. It contains the basic functionality for model training
    (particularly suited for large-scale training), including data parallel (DDP/FSDP), model weight average (EMA),
    mixed-precision training (fp16/bf16).

    Attributes:
        checkpointer (Checkpointer): checkpointer object to save/load model weights and optimizer states.
        training_timer (misc.Timer): Timer object to time code blocks and functions.
    """

    def __init__(self, config):
        """Constructor of the trainer.

        Args:
            config (Config): The config object for the Imaginaire codebase.
        """
        super().__init__()
        self.config = config
        # Set up the distributed computing environment.
        with distributed_init():
            distributed.init()
            # Set up parallel states.
            if hasattr(config.model, "context_parallel_size"):
                if config.model_parallel.context_parallel_size > 1:
                    raise ValueError(
                        "Both config.model.context_parallel_size and config.model_parallel.context_parallel_size are set. "
                        "config.model.context_parallel_size is deprecated. Please only set config.model_parallel.context_parallel_size."
                    )
                else:
                    log.critical(
                        "Using deprecated config.model.context_parallel_size. Please use config.model_parallel.context_parallel_size instead."
                    )
                    config.model_parallel.context_parallel_size = config.model.context_parallel_size
            if USE_MEGATRON:
                if (
                    "create_gloo_process_groups"
                    in inspect.signature(parallel_state.initialize_model_parallel).parameters
                ):
                    parallel_state.initialize_model_parallel(
                        pipeline_model_parallel_size=config.model_parallel.pipeline_model_parallel_size,
                        tensor_model_parallel_size=config.model_parallel.tensor_model_parallel_size,
                        context_parallel_size=config.model_parallel.context_parallel_size,
                        create_gloo_process_groups=False,
                    )
                else:
                    parallel_state.initialize_model_parallel(
                        pipeline_model_parallel_size=config.model_parallel.pipeline_model_parallel_size,
                        tensor_model_parallel_size=config.model_parallel.tensor_model_parallel_size,
                        context_parallel_size=config.model_parallel.context_parallel_size,
                    )
                # `config.model_parallel.sequence_parallel` is a bool that indicates whether to use sequence parallelism.
                # It is not part of the original `parallel_state` API, so we need to set it manually.
                parallel_state.sequence_parallel = config.model_parallel.sequence_parallel
                if parallel_state.sequence_parallel:
                    os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] = "1"

        # Create the local job directory, save the config file, and pipe to a local log.
        if distributed.is_rank0():
            os.makedirs(config.job.path_local, exist_ok=True)
            # Save the config as .pkl for reproducibility.
            LazyConfig.save_pkl(config, f"{config.job.path_local}/config.pkl")
            # Save the config as .yaml for reading or parsing experiment hyperparameters.
            LazyConfig.save_yaml(config, f"{config.job.path_local}/config.yaml")
        dist.barrier()
        if INTERNAL:
            log.init_loguru_file(f"{config.job.path_local}/stdout.log")
            if distributed.is_rank0():
                # Print important environment variables and the effective config.
                log.info("Config:\n" + config.pretty_print(use_color=True))
            misc.print_environ_variables(["TORCH_HOME", "IMAGINAIRE_OUTPUT_ROOT", "ENABLE_ONELOGGER"])
        else:
            misc.print_environ_variables(["HF_HOME", "IMAGINAIRE_OUTPUT_ROOT"])
        # Set the random seed. If multi-GPU, different ranks are set with different seeds.
        misc.set_random_seed(seed=config.trainer.seed, by_rank=True)
        # Initialize cuDNN.
        torch.backends.cudnn.deterministic = config.trainer.cudnn.deterministic
        torch.backends.cudnn.benchmark = config.trainer.cudnn.benchmark
        # Initialize the callback functions.
        self.callbacks = callback.CallBackGroup(config=config, trainer=self)
        # Initialize the model checkpointer.
        if config.checkpoint.type is None:
            self.checkpointer = Checkpointer(config.checkpoint, config.job, callbacks=self.callbacks)
        else:
            self.checkpointer: Checkpointer = instantiate(
                config.checkpoint.type, config.checkpoint, config.job, callbacks=self.callbacks
            )
        # Initialize the timer for speed benchmarking.
        self.training_timer = misc.TrainingTimer()
        # Initialize Straggler Detection
        self.straggler_detector = StragglerDetectorV2(
            enabled=self.config.trainer.straggler_detection.enabled,
            report_freq=self.config.trainer.straggler_detection.report_freq,
            profile_freq=self.config.trainer.straggler_detection.profile_freq,
            max_diff=self.config.trainer.straggler_detection.max_diff,
            raise_error=self.config.trainer.straggler_detection.raise_error,
            save_s3=self.config.trainer.straggler_detection.save_s3,
        )
        misc.set_torch_compile_options(
            self.config.trainer.compile_config.recompile_limit, self.config.trainer.compile_config.use_duck_shape
        )
        self.straggler_detector.initialize()
        # Send a TimeoutError if a training step takes over timeout_period seconds.
        signal.signal(signal.SIGALRM, functools.partial(misc.timeout_handler, config.trainer.timeout_period))  # type: ignore

    def _fetch_and_broadcast_data(
        self,
        model: ImaginaireModel,
        dataloader_iter,
        iteration: int,
        *,
        validation: bool = False,
    ):
        """
        Fetches data from the dataloader on the batch owner rank and broadcasts it to all other ranks in the Context Parallel group if CP is enabled.
        When CP is disabled, data is fetched from the dataloader on the current rank and no broadcasting is needed.

        Args:
            model (ImaginaireModel): The model containing parallel dimensions info.
            dataloader_iter: Iterator for the dataloader.
            iteration (int): Current iteration number to determine the batch owner.
            validation: Fix the CP owner and report fetch failures across all ranks.

        Returns:
            tuple: (data_batch, stop_signal)
                - data_batch: The fetched data batch (or None if stopped/not owner).
                - stop_signal (bool): True if StopIteration was encountered.
        """
        data_batch = None
        stop_signal = False
        error_message = None
        fetch_error: Exception | None = None
        parallel_dims = getattr(model, "parallel_dims", None)
        cp_enabled = parallel_dims is not None and parallel_dims.cp_enabled
        batch_owner_rank = select_batch_owner_rank(
            iteration,
            parallel_dims.cp_mesh.size() if cp_enabled else None,
            validation=validation,
        )
        is_batch_owner = not cp_enabled or parallel_dims.cp_rank == batch_owner_rank
        if is_batch_owner:
            try:
                data_batch = next(dataloader_iter)
            except StopIteration:
                stop_signal = True
            except Exception as error:
                fetch_error = error
                error_message = f"{type(error).__name__}: {error}"
        if cp_enabled:
            # One CP rank loads the batch, then broadcasts data, stop, and any
            # Python-side fetch failure so its peers do not wait forever.
            objs = [data_batch, stop_signal, error_message]
            global_src_rank = dist.get_global_rank(
                parallel_dims.cp_mesh.get_group(), batch_owner_rank
            )
            dist.broadcast_object_list(
                objs,
                src=global_src_rank,
                group=parallel_dims.cp_mesh.get_group(),
            )
            data_batch, stop_signal, error_message = objs

        if validation:
            # Validation calls this exactly once per val_iter on every rank.
            # An exhausted CP group still participates before the world-level
            # stop decision, so collective counts cannot diverge by loader size.
            world_size = distributed.get_world_size()
            gathered_errors = [None] * world_size
            reported_error = error_message if is_batch_owner else None
            if world_size > 1:
                dist.all_gather_object(gathered_errors, reported_error)
            else:
                gathered_errors = [reported_error]
            errors = [
                f"rank {rank}: {error}"
                for rank, error in enumerate(gathered_errors)
                if error is not None
            ]
            if errors:
                raise RuntimeError(
                    "Dataloader fetch failed: " + "; ".join(errors)
                ) from fetch_error
        elif error_message is not None:
            raise RuntimeError(f"Dataloader fetch failed: {error_message}") from fetch_error
        return data_batch, stop_signal

    def train(
        self,
        model: ImaginaireModel,
        dataloader_train: torch.utils.data.DataLoader,
        dataloader_val: torch.utils.data.DataLoader,
    ) -> None:
        """The training function.

        Args:
            model (ImaginaireModel): The PyTorch model.
            dataloader_train (torch.utils.data.DataLoader): The training data loader.
            dataloader_val (torch.utils.data.DataLoader): The validation data loader.
        """
        # Leaving this for backward compability for now, but we can think about moving this to model.on_train_start for all models.
        model = model.to("cuda", memory_format=self.config.trainer.memory_format)  # type: ignore
        model.on_train_start(self.config.trainer.memory_format)

        # Initialize the optimizer, scheduler, and grad_scaler.
        self.callbacks.on_optimizer_init_start()
        optimizer, scheduler = model.init_optimizer_scheduler(self.config.optimizer, self.config.scheduler)
        grad_scaler = torch.amp.GradScaler("cuda", **self.config.trainer.grad_scaler_args)
        self.callbacks.on_optimizer_init_end()
        # Load the model checkpoint and get the starting iteration number.
        iteration = self.checkpointer.load(model, optimizer, scheduler, grad_scaler)
        if hasattr(dataloader_train, "set_start_iteration"):
            dataloader_train.set_start_iteration(iteration * self.config.trainer.grad_accum_iter)
        grad_accum_iter = 0
        log.critical(f"Distributed parallelism mode: {self.config.trainer.distributed_parallelism}")
        if self.config.trainer.distributed_parallelism == "ddp":
            # Create a DDP model wrapper.
            model_ddp = distributed.parallel_model_wrapper(self.config.trainer.ddp, model)
        elif self.config.trainer.distributed_parallelism == "fsdp":
            model_ddp = model
        else:
            raise ValueError(f"Unknown distributed parallelism mode: {self.config.trainer.distributed_parallelism}")
        log.info("Starting training...")
        sm_carveout = int(os.environ.get("GROUPED_MM_SM_CARVEOUT", "0"))
        if sm_carveout:
            torch._C._set_sm_carveout_experimental(sm_carveout)
            log.info(f"Set SM carveout to {sm_carveout}")
        self.callbacks.on_train_start(model, iteration=iteration)
        # Initial validation.
        if self.config.trainer.run_validation and iteration == 0 and self.config.trainer.run_validation_on_start:
            self.validate(model, dataloader_val, iteration=iteration)

        if self.config.trainer.save_zero_checkpoint and iteration == 0:
            self.checkpointer.save(model, optimizer, scheduler, grad_scaler, iteration=0)

        if torch.are_deterministic_algorithms_enabled():
            # Re-seed all global RNGs after init (model load, checkpoint load, compile warmup,
            # callbacks) so data-augmentation randomness starts from a deterministic state
            # regardless of how much RNG state init consumed.
            misc.set_random_seed(seed=self.config.trainer.seed, by_rank=True)
        with (
            maybe_enable_profiling(self.config, global_step=iteration) as torch_profiler,
            maybe_enable_memory_snapshot(self.config, global_step=iteration) as memory_profiler,
            maybe_enable_nsys_profiling(self.config, global_step=iteration) as nsys_profiler,
        ):
            while iteration < self.config.trainer.max_iter:
                dataloader_train_iter = iter(dataloader_train)
                while iteration < self.config.trainer.max_iter:
                    self.callbacks.on_before_dataloading(iteration)
                    try:
                        with (
                            self.training_timer("dataloader_train"),
                            self.straggler_detector.profile_section(
                                "dataloading",
                                self.config.trainer.straggler_detection.analyze_dataloading,
                                profile_cuda=False,
                            ),
                        ):
                            data_batch, stop_signal = self._fetch_and_broadcast_data(
                                model,
                                dataloader_train_iter,
                                iteration,
                            )
                            if stop_signal:
                                raise StopIteration
                    except StopIteration:
                        break
                    finally:
                        self.callbacks.on_after_dataloading(iteration)
                    # Move all tensors in the data batch to GPU device.
                    data_batch = misc.to(data_batch, device="cuda")
                    # The actual training step.
                    self.callbacks.on_training_step_start(model, data_batch, iteration=iteration)
                    self.callbacks.on_training_step_batch_start(model, data_batch, iteration=iteration)
                    if not model.training:
                        model_ddp.train()
                    assert model_ddp.training, "model_ddp is not in training mode."
                    assert model.training, "model is not in training mode."
                    output_batch, loss, grad_accum_iter = self.training_step(
                        model_ddp,
                        optimizer,
                        scheduler,
                        grad_scaler,
                        data_batch,
                        iteration=iteration,
                        grad_accum_iter=grad_accum_iter,
                    )
                    self.callbacks.on_training_step_batch_end(
                        model, data_batch, output_batch, loss, iteration=iteration
                    )
                    # If the gradients are still being accumulated, continue to load the next training batch.
                    if grad_accum_iter != 0:
                        continue
                    # Do the following when an actual optimizer (update) step has been made.
                    iteration += 1
                    # Save checkpoint.
                    if iteration % self.config.checkpoint.save_iter == 0:
                        self.checkpointer.save(model, optimizer, scheduler, grad_scaler, iteration=iteration)
                    self.callbacks.on_training_step_end(model, data_batch, output_batch, loss, iteration=iteration)
                    # Validation.
                    if self.config.trainer.run_validation and iteration % self.config.trainer.validation_iter == 0:
                        self.validate(model, dataloader_val, iteration=iteration)
                    # This iteration is successful; reset the timeout signal.
                    signal.alarm(self.config.trainer.timeout_period)
                    self.straggler_detector.generate_report(iteration)
                    if torch_profiler:
                        torch_profiler.step()
                    if memory_profiler:
                        memory_profiler.step()
                    if nsys_profiler:
                        nsys_profiler.step()
        log.success("Done with training.")
        if sm_carveout:
            torch._C._set_sm_carveout_experimental(None)
        if iteration % self.config.checkpoint.save_iter != 0:
            self.checkpointer.save(model, optimizer, scheduler, grad_scaler, iteration=iteration)
        self.callbacks.on_train_end(model, iteration=iteration)
        self.checkpointer.finalize()
        distributed.barrier()
        self.callbacks.on_app_end()
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()

    def training_step(
        self,
        model_ddp: torch.nn.Module | distributed.DistributedDataParallel,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        grad_scaler: torch.amp.GradScaler,
        data: dict[str, torch.Tensor],
        iteration: int = 0,
        grad_accum_iter: int = 0,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, int]:
        """The training step.

        Args:
            model_ddp (torch.nn.Module | distributed.DistributedDataParallel): The model with a DDP wrapper or, the bare
              module, depending on whether distributed training is enabled or not.
            optimizer (torch.optim.Optimizer): The model optimizer.
            scheduler (torch.optim.lr_scheduler.LRScheduler): The optimization scheduler.
            grad_scaler (torch.amp.GradScaler): The gradient scaler (for mixed precision training).
            data (dict[str, torch.Tensor]): Data batch (dictionary of tensors).
            iteration (int): Current iteration number.
            grad_accum_iter (int): Number of gradient accumulation iterations.

        Returns:
            output (dict[str, torch.Tensor]): The model output from the training data batch (dictionary of tensors).
            loss (torch.Tensor): The total loss of the training data batch.
        """
        # Only let DDP sync gradient at the last iteration of the gradient accumulation window
        with distributed.ddp_sync_grad(model_ddp, grad_accum_iter == self.config.trainer.grad_accum_iter - 1):
            self.callbacks.on_before_forward(iteration=iteration)
            with self.training_timer("forward"):
                with self.straggler_detector.profile_section(
                    "fwd", self.config.trainer.straggler_detection.analyze_forward
                ):
                    output_batch, loss = model_ddp.training_step(data, iteration)
            self.callbacks.on_after_forward(iteration=iteration)
            model = model_ddp.module if self.config.trainer.distributed_parallelism == "ddp" else model_ddp
            self.callbacks.on_before_backward(model, loss, iteration=iteration)
            with self.training_timer("backward"):
                with self.straggler_detector.profile_section(
                    "bwd", self.config.trainer.straggler_detection.analyze_backward
                ):
                    loss_scaled = grad_scaler.scale(loss / self.config.trainer.grad_accum_iter)
                    loss_scaled.backward()
                    model.on_after_backward()
            self.callbacks.on_after_backward(model, iteration=iteration)
        grad_accum_iter += 1
        if grad_accum_iter == self.config.trainer.grad_accum_iter:
            with self.training_timer("optimizer_step"):
                with self.straggler_detector.profile_section(
                    "opt", self.config.trainer.straggler_detection.analyze_optimizer
                ):
                    self.callbacks.on_before_optimizer_step(
                        model, optimizer, scheduler, grad_scaler, iteration=iteration
                    )
                    self._optimizer_step(model, optimizer, scheduler, grad_scaler, iteration=iteration)
                    self.callbacks.on_before_zero_grad(model, optimizer, scheduler, iteration=iteration)
                    model.on_before_zero_grad(optimizer, scheduler, iteration=iteration)
                    self._zero_grad(model, optimizer, iteration)
            grad_accum_iter = 0
        return output_batch, loss, grad_accum_iter

    def _optimizer_step(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        grad_scaler: torch.amp.GradScaler,
        iteration: int,
    ) -> None:
        """Execute the optimizer step. Override to customise (e.g. PhaseOptimizer)."""
        grad_scaler.step(optimizer)
        grad_scaler.update()
        scheduler.step()

    def _zero_grad(self, model: torch.nn.Module, optimizer: torch.optim.Optimizer, iteration: int) -> None:
        """Zero gradients. Override to customise (e.g. PhaseOptimizer)."""
        optimizer.zero_grad(set_to_none=True)

    @torch.no_grad()
    def validate(self, model: ImaginaireModel, dataloader_val: torch.utils.data.DataLoader, iteration: int = 0) -> None:
        """Validate for the configured number of iterations.

        Args:
            model (ImaginaireModel): The PyTorch model.
            dataloader_val (torch.utils.data.DataLoader): The validation data loader.
            iteration (int): Current iteration number.
        """
        max_val_iter = self.config.trainer.max_val_iter
        if dataloader_val is None:
            raise ValueError("Validation requires a configured dataloader_val")
        if max_val_iter is not None and max_val_iter <= 0:
            raise ValueError(f"trainer.max_val_iter must be positive or None, got {max_val_iter}")
        training_modes = snapshot_training_modes(model)
        saved_rand_state = rand_state.get_rand_state_dict()
        try:
            misc.set_random_seed(seed=self.config.trainer.seed, by_rank=True)
            self.callbacks.on_validation_start(model, dataloader_val, iteration=iteration)
            model.eval()
            with ema.ema_scope(
                model,
                enabled=use_ema_for_validation(
                    model.config.ema.enabled,
                    self.config.trainer.validation_use_ema,
                ),
            ):
                dataloader_val_iter = iter(dataloader_val)
                val_iter = 0
                while max_val_iter is None or val_iter < max_val_iter:
                    data_batch, stop_signal = self._fetch_and_broadcast_data(
                        model,
                        dataloader_val_iter,
                        val_iter,
                        validation=True,
                    )
                    stop = torch.tensor(stop_signal, dtype=torch.uint8, device="cuda")
                    if distributed.get_world_size() > 1:
                        dist.all_reduce(stop, op=dist.ReduceOp.MAX)
                    if stop.item():
                        # Stop globally at the shortest finite loader. The
                        # production bounded validator uses an infinite iterable,
                        # so max_val_iter determines its exact coverage.
                        break
                    data_batch = misc.to(data_batch, device="cuda")
                    self.callbacks.on_validation_step_start(model, data_batch, iteration=iteration)
                    output_batch, loss = model.validation_step(data_batch, iteration)
                    self.callbacks.on_validation_step_end(model, data_batch, output_batch, loss, iteration=iteration)
                    val_iter += 1
            self.callbacks.on_validation_end(model, iteration=iteration)
        finally:
            restore_training_modes(training_modes)
            rand_state.set_rand_state_dict(saved_rand_state)
