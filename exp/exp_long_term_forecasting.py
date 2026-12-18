import sys

from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import os
import time
import torch
import torch.nn.functional as F
import warnings

import numpy as np

from exp.exp_basic import Exp_Basic
from utils.sobolev_h import resolve_sobolev_h_list
from utils.tools import EarlyStopping, ensure_path, Scheduler

warnings.filterwarnings('ignore')

class Exp_Long_Term_Forecast(Exp_Basic):
    def __init__(self, args):
        # DLinear checks task_name in forward(), need to set it to long_term_forecast
        args.task_name = 'long_term_forecast'
        super(Exp_Long_Term_Forecast, self).__init__(args)
        self.seq_len = args.seq_len
        self.pred_len = args.pred_len
        self.label_len = args.label_len

        if args.sobolev_loss_mode not in {"base", "bb1", "bb2"}:
            raise ValueError("sobolev_loss_mode only supports: base, bb1, bb2")

        self.W = None
        self.W1 = None
        self.W2 = None

        # Fixed h can be initialized immediately. 
        # Train-time wn h is initialized after data_provider builds train_data, so h search reuses the exact normalized training matrix used by the model.
        if args.h_mode == "wn":
            if not args.is_training:
                self._init_sobolev_kernels_wn()
        elif args.h_mode == "fixed":
            self._init_sobolev_kernels()
        else:
            raise ValueError(f"Unsupported h_mode: {args.h_mode}")

        print(f"[INIT] Sobolev Loss Mode: {args.sobolev_loss_mode}, loss_h: {args.loss_h}, loss_a1: {args.loss_a1}")

    def _init_sobolev_kernels_wn(self, train_data=None):
        device = self.device
        h_list = torch.tensor(resolve_sobolev_h_list(self.args, train_data=train_data), dtype=torch.float32, device=device)
        L = self.pred_len
        C = self.args.enc_in  # number of channels
        if h_list.numel() != C:
            raise ValueError(f"h list length for {self.args.data_path} is {h_list.numel()}, but enc_in is {C}")

        grid = torch.arange(L, dtype=torch.float32, device=device)
        dist = grid.view(-1, 1) - grid.view(1, -1)
        dist_sq = dist ** 2

        self.W = []
        self.W1 = []
        self.W2 = []

        for c in range(C):

            h = h_list[c] if h_list is not None else self.args.loss_h

            K = torch.exp(-0.5 * dist_sq / (h ** 2))
            sum_K = K.sum(dim=1, keepdim=True)

            W = K / sum_K

            dK_dt = (-(dist / (h ** 2))) * K
            dsum_dt = dK_dt.sum(dim=1, keepdim=True)

            W1 = (dK_dt * sum_K - K * dsum_dt) / (sum_K ** 2)

            d2K_dt2 = ((dist_sq / (h ** 4)) - (1.0 / (h ** 2))) * K
            d2sum_dt2 = d2K_dt2.sum(dim=1, keepdim=True)

            W2 = (d2K_dt2 / sum_K) - \
                (2.0 * dK_dt * dsum_dt + K * d2sum_dt2) / (sum_K ** 2) + \
                (2.0 * K * (dsum_dt ** 2)) / (sum_K ** 3)

            self.W.append(W)
            self.W1.append(W1)
            self.W2.append(W2)

        self.W = torch.stack(self.W, dim=0)     # (C, L, L)
        self.W1 = torch.stack(self.W1, dim=0)
        self.W2 = torch.stack(self.W2, dim=0)

    def _init_sobolev_kernels(self):
        L = self.pred_len
        h = self.args.loss_h
        device = self.device

        grid = torch.arange(L, dtype=torch.float32, device=device)
        dist = grid.view(-1, 1) - grid.view(1, -1)
        dist_sq = dist ** 2

        K = torch.exp(-0.5 * dist_sq / (h ** 2))
        sum_K = K.sum(dim=1, keepdim=True)

        self.W = K / sum_K

        dK_dt = (-(dist / (h ** 2))) * K
        dsum_dt = dK_dt.sum(dim=1, keepdim=True)
        self.W1 = (dK_dt * sum_K - K * dsum_dt) / (sum_K ** 2)

        d2K_dt2 = ((dist_sq / (h ** 4)) - (1.0 / (h ** 2))) * K
        d2sum_dt2 = d2K_dt2.sum(dim=1, keepdim=True)
        self.W2 = (d2K_dt2 / sum_K) - \
            (2.0 * dK_dt * dsum_dt + K * d2sum_dt2) / (sum_K ** 2) + \
            (2.0 * K * (dsum_dt ** 2)) / (sum_K ** 3)

    def _apply_sobolev_kernel(self, W, x):
        if W.dim() == 2:
            return torch.matmul(W, x)
        if W.dim() == 3:
            return torch.einsum('clm,bmc->blc', W, x)
        raise ValueError(f"Unsupported Sobolev kernel shape: {tuple(W.shape)}")

    def _loss_by_name(self, pred, true, loss_type):
        loss_type = loss_type.lower()
        if loss_type == 'mae':
            return F.l1_loss(pred, true)
        return F.mse_loss(pred, true)

    def _origin_loss(self, outputs, batch_y):
        return self._loss_by_name(outputs, batch_y, self.args.loss)

    def _zero_res_losses(self, outputs, batch_y):
        W = self.W.to(outputs.device)
        true_trend = self._apply_sobolev_kernel(W, batch_y)
        pred_trend = self._apply_sobolev_kernel(W, outputs)
        losses = {
            'zero': self._loss_by_name(pred_trend, true_trend, self.args.auxi_loss0),
        }
        if self.args.loss_ar != 0:
            losses['res'] = self._loss_by_name(
                outputs - pred_trend,
                batch_y - true_trend,
                self.args.auxi_lossr,
            )
        return losses

    def _derivative_loss(self, W, outputs, batch_y, loss_type):
        W = W.to(outputs.device)
        return self._loss_by_name(
            self._apply_sobolev_kernel(W, outputs),
            self._apply_sobolev_kernel(W, batch_y),
            loss_type,
        )

    def _average_loss_items(self, loss_items):
        return {
            key: np.average(values) if values else float('nan')
            for key, values in loss_items.items()
        }

    def _format_loss_item(self, loss_items, key):
        value = loss_items.get(key)
        return f"{value.item():.7f}" if value is not None else "nan"

    def _sobolev_loss(self, outputs, batch_y):
        mode = self.args.sobolev_loss_mode

        if mode == 'base':
            losses = {'org': self._origin_loss(outputs, batch_y)}
            return losses['org'], losses

        if mode == 'bb1':
            losses = {
                'org': self._origin_loss(outputs, batch_y),
            }
            total = self.args.loss_ao * losses['org']
            if self.args.loss_a1 != 0:
                losses['one'] = self._derivative_loss(self.W1, outputs, batch_y, self.args.auxi_loss1)
                a1 = self.args.loss_a1 * (losses['org'] / (losses['one'] + 1e-8)).detach()
                total = total + a1 * losses['one']
            if self.args.loss_a2 != 0:
                losses['two'] = self._derivative_loss(self.W2, outputs, batch_y, self.args.auxi_loss2)
                a2 = self.args.loss_a2 * (losses['org'] / (losses['two'] + 1e-8)).detach()
                total = total + a2 * losses['two']
            return total, losses

        losses = self._zero_res_losses(outputs, batch_y)
        if not self.args.time_test:
            losses['org'] = self._origin_loss(outputs, batch_y)
        total = self.args.loss_a0 * losses['zero']
        if self.args.loss_ar != 0:
            ar = self.args.loss_ar * (losses['zero'] / (losses['res'] + 1e-8)).detach()
            total = total + ar * losses['res']
        if self.args.loss_a1 != 0:
            losses['one'] = self._derivative_loss(self.W1, outputs, batch_y, self.args.auxi_loss1)
            a1 = self.args.loss_a1 * (losses['zero'] / (losses['one'] + 1e-8)).detach()
            total = total + a1 * losses['one']
        if self.args.loss_a2 != 0:
            losses['two'] = self._derivative_loss(self.W2, outputs, batch_y, self.args.auxi_loss2)
            a2 = self.args.loss_a2 * (losses['zero'] / (losses['two'] + 1e-8)).detach()
            total = total + a2 * losses['two']
        # if self.step % 200 == 0:
        #     details = ', '.join(f"{key}={value.item():.6f}" for key, value in losses.items())
        #     print(f"[BB2 MODE] {details}, total={total.item():.6f}")
        return total, losses

    def train(self, setting):
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')

        if self.args.h_mode == "wn" and self.W is None:
            self._init_sobolev_kernels_wn(train_data=train_data)

        path = os.path.join(self.args.checkpoints, setting)
        ensure_path(path)
        res_path = os.path.join(self.args.results, setting)
        ensure_path(res_path)
        self.writer = self._create_writer(res_path)

        time_now = time.time()

        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        model_optim = self._select_optimizer()
        scheduler = Scheduler(model_optim, self.args, train_steps)
        criterion = self._select_criterion()

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        for epoch in range(self.args.train_epochs):
            self.epoch = epoch + 1
            iter_count = 0
            train_loss = []
            loss_items = {key: [] for key in ['org', 'zero', 'res', 'one', 'two']}

            lr_cur = scheduler.get_lr()
            lr_cur = lr_cur[0] if isinstance(lr_cur, list) else lr_cur
            self.writer.add_scalar(f'{self.pred_len}/train/lr', lr_cur, self.epoch)

            self.model.train()
            epoch_time = time.time()
            for i, batch in enumerate(train_loader):
                self.step += 1
                iter_count += 1
                model_optim.zero_grad()

                batch_x, batch_y, batch_x_mark, batch_y_mark, batch_cycle = self._unpack_batch(batch)
                outputs, batch_y, _ = self.forward_step(batch_x, batch_y, batch_x_mark, batch_y_mark, batch_cycle)

                loss, losses = self._sobolev_loss(outputs, batch_y)

                train_loss.append(loss.item())
                for key, value in losses.items():
                    loss_items[key].append(value.item())

                self.writer.add_scalar(f'{self.pred_len}/train_iter/loss', loss.item(), self.step)
                for key, value in losses.items():
                    self.writer.add_scalar(f'{self.pred_len}/train_iter/loss_{key}', value.item(), self.step)

                if (i + 1) % 100 == 0:
                    print(
                        "\titers: {}, epoch: {} | loss: {:.7f} | loss_org: {} | loss_one: {}".format(
                            i + 1,
                            self.epoch,
                            loss.item(),
                            self._format_loss_item(losses, 'org'),
                            self._format_loss_item(losses, 'one'),
                        )
                    )
                    cost_time = time.time() - time_now
                    speed = cost_time / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; cost time: {:.4f}s; left time: {:.4f}s'.format(
                        speed, cost_time, left_time))
                    iter_count = 0
                    time_now = time.time()

                if self.args.use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    loss.backward()
                    model_optim.step()

                if self.args.lradj in ['TST']:
                    scheduler.step(verbose=(i + 1 == train_steps))

            epoch_seconds = time.time() - epoch_time
            print("Epoch: {} cost time: {}".format(epoch + 1, epoch_seconds))
            train_loss = np.average(train_loss)
            avg_losses = self._average_loss_items(loss_items)

            if self.args.time_test:
                ms_per_iter = epoch_seconds * 1000.0 / train_steps
                print(
                    "TIME_TEST "
                    f"setting={setting} "
                    f"epoch={epoch + 1} "
                    f"train_seconds={epoch_seconds:.6f} "
                    f"train_steps={train_steps} "
                    f"ms_per_iter={ms_per_iter:.6f} "
                    f"train_loss={train_loss:.7f} "
                    f"loss_org={avg_losses['org']:.7f} "
                    f"loss_zero={avg_losses['zero']:.7f} "
                    f"loss_res={avg_losses['res']:.7f} "
                    f"loss_one={avg_losses['one']:.7f} "
                    f"loss_two={avg_losses['two']:.7f}"
                )
                continue

            vali_loss = self.vali(vali_data, vali_loader, criterion)
            test_loss = self.vali(test_data, test_loader, criterion)

            self.writer.add_scalar(f'{self.pred_len}/train/loss', train_loss, self.epoch)
            train_mse = avg_losses['org']
            if not np.isnan(train_mse):
                self.writer.add_scalar(f'{self.pred_len}/train/mse', train_mse, self.epoch)
            for key, value in avg_losses.items():
                if not np.isnan(value):
                    self.writer.add_scalar(f'{self.pred_len}/train/loss_{key}', value, self.epoch)
            self.writer.add_scalar(f'{self.pred_len}/vali/loss', vali_loss, self.epoch)
            self.writer.add_scalar(f'{self.pred_len}/test/loss', test_loss, self.epoch)

            print(
                "Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Train MSE: {3:.7f} "
                "Vali Loss: {4:.7f} Test Loss: {5:.7f}".format(
                    epoch + 1, train_steps, train_loss, train_mse, vali_loss, test_loss
                )
            )
            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

            if self.args.lradj not in ['TST']:
                scheduler.step(vali_loss, self.epoch)

        if not self.args.time_test:
            best_model_path = os.path.join(path, 'checkpoint.pth')
            if os.path.exists(best_model_path):
                self.model.load_state_dict(torch.load(best_model_path, map_location=self.device))
                if self.args.no_save:
                    os.remove(best_model_path)
                    try:
                        os.rmdir(path)
                    except OSError:
                        pass

        return self.model
