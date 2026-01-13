
import { CurriculumStage } from './types';

export const CONFIG = {
  // Arena
  CANVAS_WIDTH: 700,
  CANVAS_HEIGHT: 500,
  AGENT_SIZE: { w: 24, h: 16 },
  REWARD_RADIUS: 10,
  OBSTACLE_SIZE: 32,
  COLLECTION_RADIUS: 25,

  // Physics
  MAX_SPEED: 4.0,
  TURN_SPEED: 0.12,
  SENSOR_COUNT: 11,
  SENSOR_LENGTH: 200,
  SENSOR_ARC: 1.1 * Math.PI, // 198 degrees

  // PPO Hyperparameters
  POPULATION_SIZE: 2,
  ROLLOUT_STEPS: 1024,
  MINI_BATCH_SIZE: 64,
  EPOCHS: 10,
  GAMMA: 0.99,
  LAMBDA: 0.95,
  CLIP_RANGE: 0.2,
  LR_START: 0.0004,
  LR_END: 0.00005,
  LR_DECAY_STEPS: 150000,
  ENTROPY_START: 0.2,
  ENTROPY_END: 0.01,
  ENTROPY_DECAY_STEPS: 150000,
  VALUE_LOSS_COEFF: 0.5,
  L2_REG: 0.001,
  DROPOUT: 0.1,

  // Reward Function
  REWARDS: {
    COLLECT: 100.0,
    LEVEL_COMPLETE: 500.0,
    WALL_COLLISION: -200.0,
    OBSTACLE_COLLISION: -200.0,
    APPROACH: 0.5,
    SPEED: 0.05,
    PROXIMITY: -2.0,
    TIME_STEP: -0.1,
    STAGNATION: -5.0,
    NOVELTY: 1.0,
  },

  // Curriculum
  CURRICULUM: [
    { level: 1, obstacles: 0, rewards: 25, threshold: 8, minSuccessRate: 0.70 },
    { level: 2, obstacles: 2, rewards: 35, threshold: 15, minSuccessRate: 0.60 },
    { level: 3, obstacles: 6, rewards: 50, threshold: 25, minSuccessRate: 0.55 },
    { level: 4, obstacles: 12, rewards: 60, threshold: 40, minSuccessRate: 0.50 }
  ] as CurriculumStage[],

  // Visuals
  COLORS: {
    BG: '#0f172a',
    GRID: '#1e293b',
    AGENT: '#3b82f6',
    REWARD: '#3b82f6',
    OBSTACLE: '#f59e0b',
    WALL: '#ef4444',
    SENSOR_EMPTY: '#475569',
    SENSOR_HIT: '#f8fafc'
  }
};
