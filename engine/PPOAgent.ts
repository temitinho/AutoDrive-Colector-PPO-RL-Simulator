
declare const tf: any;
import { Experience } from '../types';
import { CONFIG } from '../config';

export class PPOAgent {
  private actorModel: any;
  private criticModel: any;
  private actorOptimizer: any;
  private criticOptimizer: any;
  private totalSteps: number = 0;

  constructor(inputDim: number, actionDim: number) {
    this.actorModel = this.buildModel(inputDim, actionDim, 'softmax');
    this.criticModel = this.buildModel(inputDim, 1, 'linear');
    
    this.actorOptimizer = tf.train.adam(CONFIG.LR_START);
    this.criticOptimizer = tf.train.adam(CONFIG.LR_START);
  }

  private buildModel(inputDim: number, outputDim: number, outputActivation: string) {
    const model = tf.sequential();
    
    // Input Batch Norm
    model.add(tf.layers.batchNormalization({ inputShape: [inputDim] }));
    
    // Hidden Layer 1
    model.add(tf.layers.dense({
      units: 256,
      activation: 'relu',
      kernelInitializer: 'heNormal',
      kernelRegularizer: tf.regularizers.l2({ l2: CONFIG.L2_REG })
    }));
    model.add(tf.layers.dropout({ rate: CONFIG.DROPOUT }));
    
    // Hidden Layer 2
    model.add(tf.layers.dense({
      units: 128,
      activation: 'relu',
      kernelInitializer: 'heNormal',
      kernelRegularizer: tf.regularizers.l2({ l2: CONFIG.L2_REG })
    }));
    model.add(tf.layers.dropout({ rate: CONFIG.DROPOUT }));
    
    // Output
    model.add(tf.layers.dense({
      units: outputDim,
      activation: outputActivation,
      kernelInitializer: 'heNormal'
    }));
    
    return model;
  }

  public getAction(observation: number[], deterministic: boolean = false) {
    return tf.tidy(() => {
      const obsTensor = tf.tensor2d([observation]);
      const probs = this.actorModel.predict(obsTensor);
      const value = this.criticModel.predict(obsTensor);
      
      const probData = probs.dataSync();
      const valueData = value.dataSync()[0];
      
      let action: number;
      if (deterministic) {
        action = Array.from(probData).indexOf(Math.max(...Array.from(probData as Float32Array)));
      } else {
        // Stochastic sampling
        const cumProbs = [];
        let sum = 0;
        for (let p of probData) {
          sum += p;
          cumProbs.push(sum);
        }
        const r = Math.random();
        action = cumProbs.findIndex(p => r <= p);
        if (action === -1) action = probData.length - 1;
      }
      
      const logProb = Math.log(probData[action] + 1e-10);
      
      return { action, value: valueData, logProb };
    });
  }

  public async train(buffer: Experience[]) {
    const learningRate = this.getAdaptiveLR();
    this.actorOptimizer.learningRate = learningRate;
    this.criticOptimizer.learningRate = learningRate;
    
    const entropyCoeff = this.getEntropyCoeff();

    const obs = buffer.map(e => e.observation);
    const actions = buffer.map(e => e.action);
    const rewards = buffer.map(e => e.reward);
    const values = buffer.map(e => e.value);
    const logProbsOld = buffer.map(e => e.logProb);
    const dones = buffer.map(e => e.done);

    // Compute GAE
    const { advantages, returns } = this.computeGAE(rewards, values, dones);

    const obsTensor = tf.tensor2d(obs);
    const actionsTensor = tf.tensor1d(actions, 'int32');
    const logProbsOldTensor = tf.tensor1d(logProbsOld);
    const advantagesTensor = tf.tensor1d(advantages);
    const returnsTensor = tf.tensor1d(returns);

    for (let epoch = 0; epoch < CONFIG.EPOCHS; epoch++) {
      const indices = Array.from({ length: buffer.length }, (_, i) => i);
      this.shuffle(indices);

      for (let i = 0; i < buffer.length; i += CONFIG.MINI_BATCH_SIZE) {
        const batchIdx = indices.slice(i, i + CONFIG.MINI_BATCH_SIZE);
        
        const bObs = tf.gather(obsTensor, batchIdx);
        const bActions = tf.gather(actionsTensor, batchIdx);
        const bLogProbsOld = tf.gather(logProbsOldTensor, batchIdx);
        const bAdvantages = tf.gather(advantagesTensor, batchIdx);
        const bReturns = tf.gather(returnsTensor, batchIdx);

        // Update Actor
        this.actorOptimizer.minimize(() => {
          const probs = this.actorModel.predict(bObs);
          const actionMask = tf.oneHot(bActions, 3);
          const selectedProbs = tf.sum(tf.mul(probs, actionMask), 1);
          const logProbsNew = tf.log(tf.add(selectedProbs, 1e-10));
          
          const ratio = tf.exp(tf.sub(logProbsNew, bLogProbsOld));
          const surr1 = tf.mul(ratio, bAdvantages);
          const surr2 = tf.mul(tf.clipByValue(ratio, 1 - CONFIG.CLIP_RANGE, 1 + CONFIG.CLIP_RANGE), bAdvantages);
          
          const policyLoss = tf.neg(tf.mean(tf.minimum(surr1, surr2)));
          
          const entropy = tf.neg(tf.mean(tf.sum(tf.mul(probs, tf.log(tf.add(probs, 1e-10))), 1)));
          const actorLoss = tf.sub(policyLoss, tf.mul(entropyCoeff, entropy));
          
          return actorLoss;
        });

        // Update Critic
        this.criticOptimizer.minimize(() => {
          const vPred = this.criticModel.predict(bObs);
          const valueLoss = tf.losses.meanSquaredError(bReturns, vPred.reshape([-1]));
          return tf.mul(CONFIG.VALUE_LOSS_COEFF, valueLoss);
        });

        tf.dispose([bObs, bActions, bLogProbsOld, bAdvantages, bReturns]);
      }
      await tf.nextFrame();
    }

    tf.dispose([obsTensor, actionsTensor, logProbsOldTensor, advantagesTensor, returnsTensor]);
    this.totalSteps += buffer.length;
  }

  private computeGAE(rewards: number[], values: number[], dones: boolean[]) {
    const advantages = new Array(rewards.length).fill(0);
    const returns = new Array(rewards.length).fill(0);
    let lastAdvantage = 0;
    
    for (let t = rewards.length - 1; t >= 0; t--) {
      const nextValue = t + 1 < rewards.length ? values[t + 1] : 0;
      const mask = dones[t] ? 0 : 1;
      const delta = rewards[t] + CONFIG.GAMMA * nextValue * mask - values[t];
      advantages[t] = delta + CONFIG.GAMMA * CONFIG.LAMBDA * mask * lastAdvantage;
      lastAdvantage = advantages[t];
      returns[t] = advantages[t] + values[t];
    }

    // Normalize advantages
    const mean = advantages.reduce((a, b) => a + b) / advantages.length;
    const std = Math.sqrt(advantages.map(x => Math.pow(x - mean, 2)).reduce((a, b) => a + b) / advantages.length) + 1e-10;
    const normalizedAdvantages = advantages.map(a => (a - mean) / std);

    return { advantages: normalizedAdvantages, returns };
  }

  private getAdaptiveLR() {
    const progress = Math.min(this.totalSteps / CONFIG.LR_DECAY_STEPS, 1.0);
    return CONFIG.LR_START + (CONFIG.LR_END - CONFIG.LR_START) * progress;
  }

  private getEntropyCoeff() {
    const progress = Math.min(this.totalSteps / CONFIG.ENTROPY_DECAY_STEPS, 1.0);
    return CONFIG.ENTROPY_START + (CONFIG.ENTROPY_END - CONFIG.ENTROPY_START) * progress;
  }

  private shuffle(array: number[]) {
    for (let i = array.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [array[i], array[j]] = [array[j], array[i]];
    }
  }

  public async exportWeights() {
    const actorWeights = await Promise.all(this.actorModel.getWeights().map(async (w: any) => ({
      data: Array.from(await w.data()),
      shape: w.shape
    })));
    const criticWeights = await Promise.all(this.criticModel.getWeights().map(async (w: any) => ({
      data: Array.from(await w.data()),
      shape: w.shape
    })));
    return JSON.stringify({ actorWeights, criticWeights, steps: this.totalSteps });
  }

  public async importWeights(jsonStr: string) {
    const { actorWeights, criticWeights, steps } = JSON.parse(jsonStr);
    this.actorModel.setWeights(actorWeights.map((w: any) => tf.tensor(w.data, w.shape)));
    this.criticModel.setWeights(criticWeights.map((w: any) => tf.tensor(w.data, w.shape)));
    this.totalSteps = steps || 0;
  }

  public getSteps() { return this.totalSteps; }
}
