import sys

from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent))

import argparse
import os
import random
import torch

import numpy as np

from exp import EXP_DICT
from utils.print_args import print_args
from utils.tools import EvalAction


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='TimesNet')

    # basic config
    parser.add_argument('--task_name', type=str, required=True, default='long_term_forecast',
                        choices=['long_term_forecast'], help='task name')
    parser.add_argument('--is_training', type=int, required=True, default=1, help='status')
    parser.add_argument('--model_id', type=str, required=True, default='test', help='model id')
    parser.add_argument('--model', type=str, required=True, default='Autoformer',
                        help='model name, options: [Autoformer, Transformer, TimesNet]')
    parser.add_argument('--fix_seed', type=int, default=2023, help='random seed')
    parser.add_argument('--random_seed', type=int, default=None, help='alias of fix_seed for TQNet/CycleNet scripts')
    parser.add_argument('--rerun', type=int, help='rerun', default=0)
    parser.add_argument('--verbose', type=int, help='verbose', default=0)
    parser.add_argument('--deterministic', type=int, help='use profiler', default=0)

    # save
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='location of model checkpoints')
    parser.add_argument('--results', type=str, default='./results/', help='location of results')
    parser.add_argument('--test_results', type=str, default='./test_results/', help='location of test results')
    parser.add_argument('--log_path', type=str, default='./result_long_term_forecast.txt', help='log path')
    parser.add_argument('--output_pred', action='store_true', help='output true and pred', default=False)
    parser.add_argument('--only_pred', action='store_true', help='only save pred.npy', default=False)
    parser.add_argument('--output_vis', action='store_true', help='output visual figures', default=False)
    parser.add_argument('--output_log', action='store_true', help='output log', default=False)
    parser.add_argument('--no_save', action='store_true', help='do not keep model checkpoints after training', default=False)
    parser.add_argument('--report_to', type=str, default='local', help='report to tensorboard or None')
    parser.add_argument('--time_test', action='store_true',
                        help='run training-only timing mode and skip validation/test output', default=False)

    # data loader
    parser.add_argument('--data_id', type=str, default='ETTm1', help='dataset name')
    parser.add_argument('--data', type=str, required=True, default='ETTm1', help='dataset type')
    parser.add_argument('--root_path', type=str, default='./data/ETT/', help='root path of the data file')
    parser.add_argument('--data_path', type=str, default='ETTh1.csv', help='data file')
    parser.add_argument('--features', type=str, default='M',
                        help='forecasting task, options: [M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate')
    parser.add_argument('--target', type=str, default='OT', help='target feature in S or MS task')
    parser.add_argument('--freq', type=str, default='h',
                        help='freq for time features encoding, options: [s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')
    parser.add_argument('--add_noise', action='store_true', help='add noise')
    parser.add_argument('--noise_amp', type=float, default=1, help='noise amplitude')
    parser.add_argument('--noise_freq_percentage', type=float, default=0.05, help='noise frequency percentage')
    parser.add_argument('--noise_seed', type=int, default=2023, help='noise seed')
    parser.add_argument('--noise_type', type=str, default='sin', help='noise type, options: [sin, normal]')
    parser.add_argument('--cutoff_freq_percentage', type=float, default=0.06, help='cutoff frequency')
    parser.add_argument('--data_percentage', type=float, default=1., help='percentage of training data')

    # forecasting task
    parser.add_argument('--seq_len', type=int, default=96, help='input sequence length')
    parser.add_argument('--label_len', type=int, default=48, help='start token length')
    parser.add_argument('--pred_len', type=int, default=96, help='prediction sequence length')
    parser.add_argument('--seasonal_patterns', type=str, default='Monthly', help='subset for M4')
    parser.add_argument('--inverse', action='store_true', help='inverse output data', default=False)

    # model define
    parser.add_argument('--top_k', type=int, default=5, help='for TimesBlock')
    parser.add_argument('--num_kernels', type=int, default=6, help='for Inception')
    parser.add_argument('--enc_in', type=int, default=7, help='encoder input size')
    parser.add_argument('--dec_in', type=int, default=7, help='decoder input size')
    parser.add_argument('--c_out', type=int, default=7, help='output size')
    parser.add_argument('--d_model', type=int, default=512, help='dimension of model')
    parser.add_argument('--n_heads', type=int, default=8, help='num of heads')
    parser.add_argument('--e_layers', type=int, default=2, help='num of encoder layers')
    parser.add_argument('--d_layers', type=int, default=1, help='num of decoder layers')
    parser.add_argument('--d_ff', type=int, default=2048, help='dimension of fcn')
    parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
    parser.add_argument('--factor', type=int, default=1, help='attn factor')
    parser.add_argument('--distil', action='store_false',
                        help='whether to use distilling in encoder, using this argument means not using distilling',
                        default=True)
    parser.add_argument('--dropout', type=float, default=0.1, help='dropout')
    parser.add_argument('--embed', type=str, default='timeF',
                        help='time features encoding, options: [timeF, fixed, learned]')
    parser.add_argument('--activation', type=str, default='gelu', help='activation')
    parser.add_argument('--output_attention', action='store_true', help='whether to output attention in ecoder')
    parser.add_argument('--channel_independence', type=int, default=0,
                        help='1: channel dependence 0: channel independence for FreTS model')
    parser.add_argument('--decomp_method', type=str, default='moving_avg',
                        help='decomposition method for TimeMixer')
    parser.add_argument('--use_norm', type=int, default=1,
                        help='whether to use normalize; True 1 False 0')
    parser.add_argument('--down_sampling_layers', type=int, default=0,
                        help='num of down sampling layers')
    parser.add_argument('--down_sampling_window', type=int, default=1,
                        help='down sampling window size')
    parser.add_argument('--down_sampling_method', type=str, default=None,
                        help='down sampling method, options: [avg, max, conv]')
    parser.add_argument('--patch_len', type=int, default=16,
                        help='patch length for TimeXer')
    parser.add_argument('--cycle', type=int, default=24, help='cycle length for TQNet/CycleNet')
    parser.add_argument('--model_type', type=str, default='mlp',
                        choices=['linear', 'mlp'], help='model type for CycleNet')
    parser.add_argument('--use_revin', type=int, default=1,
                        help='1: use RevIN for TQNet/CycleNet, 0: disable')

    # optimization
    parser.add_argument('--optim_type', type=str, default='adam', help='optimizer type')
    parser.add_argument('--num_workers', type=int, default=10, help='data loader num workers')
    parser.add_argument('--itr', type=int, default=1, help='experiments times')
    parser.add_argument('--train_epochs', type=int, default=10, help='train epochs')
    parser.add_argument('--warmup_steps', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=32, help='batch size of train input data')
    parser.add_argument('--auxi_batch_size', type=int, default=1024, help='batch size of test input data')
    parser.add_argument('--test_batch_size', type=int, default=1, help='batch size of test input data')
    parser.add_argument('--patience', type=int, default=3, help='early stopping patience')
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='optimizer learning rate')
    parser.add_argument('--des', type=str, default='test', help='exp description')
    parser.add_argument('--lradj', action=EvalAction, default='type1', help='adjust learning rate')
    parser.add_argument('--step_size', type=int, default=1, help='step size for learning rate decay')
    parser.add_argument('--lr_decay', type=float, default=0.5, help='decay rate for learning rate')
    parser.add_argument('--min_lr', type=float, default=1e-6, help='minimum learning rate')
    parser.add_argument('--mode', type=int, default=0, help='mode for learning rate decay')
    parser.add_argument('--use_amp', action='store_true', help='use automatic mixed precision training', default=False)
    parser.add_argument('--pct_start', type=float, default=0.2, help='Warmup ratio for the learning rate scheduler')
    ############################################White Noise Best H############################################
    parser.add_argument('--h_mode', type=str, default='wn', choices=['fixed', 'wn'], help='mode for h parameter')
    parser.add_argument('--loss_h', type=float, default=3.0, help='Gaussian kernel bandwidth for loss')
    parser.add_argument('--h_cache_path', type=str, default='./cache/sobolev_h/best_h_cache.json', help='cache file for train-only wn h values')
    parser.add_argument('--h_min', type=float, default=0.1, help='minimum h for wn h search')
    parser.add_argument('--h_max', type=float, default=20.0, help='maximum h for wn h search')
    parser.add_argument('--h_step', type=float, default=0.1, help='step size for wn h search')
    parser.add_argument('--h_target_length', type=int, default=96, help='window length for wn h search')
    parser.add_argument('--h_window_stride', type=int, default=96, help='window stride for wn h search; default h_target_length')
    parser.add_argument('--h_fixed_lag', type=int, default=24, help='Ljung-Box max lag for wn h search')
    parser.add_argument('--h_n_jobs', type=int, default=1, help='parallel jobs for wn h search')

    ############################################Sobolev loss############################################
    # Original sequence (original) = smoothed sequence (smooth) + residual sequence (residual)
    # First-order derivative sequence (velocity) = derivative of the smoothed sequence
    # Second-order derivative sequence (accel) = derivative of the first-order derivative sequence
    # Loss function and weight for the original sequence
    parser.add_argument('--loss', type=str, default='MSE', help='loss function for original loss')
    parser.add_argument('--loss_ao', type=float, default=1.0, help='weight for smoothness MSE loss')
    # Loss function and weight for the smoothed sequence
    parser.add_argument('--auxi_loss0', type=str, default='MAE', help='loss function for smoothness loss')
    parser.add_argument('--loss_a0', type=float, default=0.8, help='weight for smoothness MSE loss')
    # Loss function and weight for the residual sequence
    parser.add_argument('--auxi_lossr', type=str, default='MSE', help='loss function for residual loss')
    parser.add_argument('--loss_ar', type=float, default=0.2, help='weight for residual MSE loss')
    # Loss function and weight for the first-order derivative sequence
    parser.add_argument('--auxi_loss1', type=str, default='MAE', help='loss function for velocity loss')
    parser.add_argument('--loss_a1', type=float, default=0.8, help='weight for velocity MSE loss')
    # Loss function and weight for the second-order derivative sequence
    parser.add_argument('--auxi_loss2', type=str, default='MAE', help='loss function for accel loss')
    parser.add_argument('--loss_a2', type=float, default=0.0, help='weight for accel loss')
    # Mode
    parser.add_argument('--sobolev_loss_mode', type=str, default='base', choices=['base', 'bb1', 'bb2'], help='sobolev loss mode')
    # base: original sequence
    # bb1: original sequence + first-order derivative sequence
    # bb2: smoothed sequence + first-order derivative sequence + residual sequence
    ############################################Sobolev loss############################################

    # GPU
    parser.add_argument('--use_gpu', type=bool, default=True, help='use gpu')
    parser.add_argument('--gpu', type=int, default=0, help='gpu')
    parser.add_argument('--thread', type=int, default=1)
    parser.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus', default=False)
    parser.add_argument('--devices', type=str, default='0,1,2,3', help='device ids of multile gpus')

    # de-stationary projector params
    parser.add_argument('--p_hidden_dims', type=int, nargs='+', default=[128, 128],
                        help='hidden layer dimensions of projector (List)')
    parser.add_argument('--p_hidden_layers', type=int, default=2, help='number of hidden layers in projector')

    parser.add_argument("--pretrain_model_path", default=None, type=str)

    parser.add_argument('--extra_metrics', action=EvalAction, default=[], help='extra_metrics')
    parser.add_argument('--local_trend_metrics', action='store_true',
                        help='calculate DTW, TDI, and PCC during test evaluation')

    args = parser.parse_args()

    args.data_id = args.data

    if args.random_seed is not None:
        args.fix_seed = args.random_seed

    fix_seed = args.fix_seed
    random.seed(fix_seed)
    torch.manual_seed(fix_seed)
    torch.cuda.manual_seed(fix_seed)
    np.random.seed(fix_seed)

    if args.deterministic:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    torch.set_num_threads(args.thread)

    args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False

    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(' ', '')
        device_ids = args.devices.split(',')
        args.device_ids = [int(id_) for id_ in device_ids]
        args.gpu = args.device_ids[0]

    print('Args in experiment:')
    print_args(args)

    if args.task_name in EXP_DICT:
        Exp = EXP_DICT[args.task_name]


    if args.is_training:
        for ii in range(args.itr):
            setting = '{}_{}_{}_pl{}_{}_{}_{}'.format(
                args.model_id,
                args.model,
                args.sobolev_loss_mode,
                args.pred_len,
                args.task_name,
                args.des,
                ii
            )

            if not args.rerun and os.path.exists(os.path.join(args.results, setting, "metrics.yaml")):
                print(f">>>>>>>setting {setting} already run, skip")
                sys.exit(0)

            exp = Exp(args)

            print('>>>>>>>start training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(setting))
            exp.train(setting)

            if args.time_test:
                torch.cuda.empty_cache()
                continue

            print('>>>>>>>validating : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
            exp.test(setting, flag='val')

            print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
            exp.test(setting)
            torch.cuda.empty_cache()
    else:
        ii = 0
        setting = '{}_{}_{}_pl{}_{}_{}_{}'.format(
            args.model_id,
            args.model,
            args.sobolev_loss_mode,
            args.pred_len,
            args.task_name,
            args.des,
            ii
        )
        exp = Exp(args)  # set experiments

        print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
        exp.test(setting, test=1)
        torch.cuda.empty_cache()
